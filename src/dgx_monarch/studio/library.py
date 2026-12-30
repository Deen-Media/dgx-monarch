"""Project membership and reviewed, atomic portable-library import/export."""
from __future__ import annotations

import json
from collections import Counter
from contextlib import closing
from copy import deepcopy
from typing import Any

from .contracts import (
    RECORD_KINDS,
    RECORD_LIMIT,
    StudioError,
    bounded_key,
    browser_json,
    canonical,
    digest,
    identifier,
    object_value,
    timestamp,
)
from .library_auxiliary import auxiliary_rows, displaced
from .library_export import export_library, portable_reference
from .library_values import project_ids, record_values, require_projects, same_json
from .store import Store, in_project

FORMAT = "dgxm.studio.library"
MAX_LIBRARY_BYTES = 4 * 1024 * 1024
# A page counts its records as the browser catalog does, so every record a save
# accepts can be listed. The page's own few bytes of framing are not counted.
PAGE_BYTES = 8 * 1024 * 1024
# The browser loads a whole kind as one catalog of at most 8 MiB
# (record_window_bytes in the published limits); saves and imports keep it there.
RECORD_WINDOW_BYTES = 8 * 1024 * 1024
AUXILIARY_LIMIT = RECORD_LIMIT
AUXILIARY_BYTES = 16 * 1024 * 1024
PREVIEW_LIMIT = 256
PREVIEW_BYTES = 32 * 1024 * 1024
IMPORT_LIMIT = RECORD_LIMIT
IMPORT_BYTES = 16 * 1024 * 1024
FULL = {"library_previews": "Studio holds as many library reviews as it can. A review expires ten minutes after it was "
                            "made; wait for that, then review this library again.",
        "library_imports": "Studio keeps the receipt of every library import, and this state directory holds as many as "
                           "it can, so it takes no further import. Records can still be saved here."}


def _browser_bytes(record: dict[str, Any]) -> int:
    """What the browser catalog counts for one record: its compact UTF-8 JSON plus one."""
    return len(browser_json(record)) + 1


def _remap_draft(draft: Any, mapping: dict[str, str], styles: dict[str, str]) -> None:
    if isinstance(draft, dict):
        if isinstance(draft.get("project_id"), str):
            draft["project_id"] = mapping.get(draft["project_id"], draft["project_id"])
        stack = draft.get("styles", [])
        if not isinstance(stack, list):
            raise StudioError("library_references", "Draft styles must be an array.")
        for style in stack:
            if isinstance(style, dict) and isinstance(style.get("id"), str):
                style["id"] = styles.get(style["id"], style["id"])


def _remap(data: dict[str, Any], mapping: dict[str, str], styles: dict[str, str] | None = None) -> dict[str, Any]:
    result = deepcopy(data)
    if "project_ids" in result:
        result["project_ids"] = [mapping.get(value, value) for value in project_ids(result)]
    if isinstance(result.get("project_id"), str):
        result["project_id"] = mapping.get(result["project_id"], result["project_id"])
    style_ids = styles or {}
    _remap_draft(result.get("draft"), mapping, style_ids)
    grid = result.get("grid_request")
    if isinstance(grid, dict):
        _remap_draft(grid.get("draft"), mapping, style_ids)
        axes = grid.get("axes", [])
        if not isinstance(axes, list):
            raise StudioError("library_references", "Grid axes must be an array.")
        for axis in axes:
            if not isinstance(axis, dict) or axis.get("name") != "styles":
                continue
            selections = axis.get("values")
            if (not isinstance(selections, list) or any(not isinstance(selection, list)
                    or any(not isinstance(identity, str) for identity in selection) for selection in selections)):
                raise StudioError("library_references", "Style axes require arrays of saved style IDs.")
            axis["values"] = [[style_ids.get(identity, identity) for identity in selection] for selection in selections]
    return result


class Library:
    def __init__(self, store: Store):
        self.store = store

    def _check_capacity(self, kind: str, rows: list[dict[str, Any]], count_limit: int, byte_limit: int) -> None:
        # Call under the store transaction so overlapping reviews are checked
        # again against the exact committed collection at apply time.
        sizes = dict(self.store.db.execute(
            "SELECT id,length(CAST(document AS BLOB)) FROM objects WHERE kind=?", (kind,)))
        sizes.update({row["id"]: len(canonical(row).encode()) for row in rows})
        if len(sizes) > count_limit or sum(sizes.values()) > byte_limit:
            raise StudioError("library_limit", FULL[kind], 409)

    def _imported(self, change: dict[str, Any]) -> dict[str, Any]:
        """The record an import change writes."""
        revision = self.store.next_revision(change["kind"], change["id"], change["revision"])
        return {**change["extensions"], "id": change["id"], "revision": revision, "data": change["data"]}

    def _missing_projects(self, changes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The project memberships an import would write without their project."""
        changes = [row for row in changes if row["action"] != "skip"]
        projects = {row["id"] for row in self.store.all("projects")} | {
            row["id"] for row in changes if row["kind"] == "projects"}
        return [{"kind": row["kind"], "id": row["id"], "project_id": project,
                 "project_ids": project_ids(row["data"]), "reason": "project_missing"}
                for row in changes for project in project_ids(row["data"]) if project not in projects]

    def save(self, kind: str, identity: str, data: dict[str, Any], revision: Any) -> dict[str, Any]:
        if kind == "experiments":
            from .experiment_records import bind_grid_record

            data = bind_grid_record(self.store, data)
        members = project_ids(data)
        if kind == "projects" and members:
            raise StudioError("project_membership", "Projects cannot be nested as library members.")
        value = {**data, "project_ids": members} if members or "project_ids" in data else data
        # The reentrant store lock keeps the checks and the save atomic.
        with self.store.lock:
            require_projects(self.store, members)
            self._check_window(kind, identity, value, revision)
            return self.store.save_record(kind, identity, value, revision)

    def _check_window(self, kind: str, identity: str, data: dict[str, Any], revision: Any) -> None:
        """Refuse a save that would take a kind's catalog past the browser window."""
        row = self.store.db.execute("SELECT revision FROM objects WHERE kind=? AND id=?", (kind, identity)).fetchone()
        if type(revision) is not int or (row[0] if row else 0) != revision:
            return  # save_record refuses a stale or malformed revision in its own words.
        old, saved = self.store.get(kind, identity) if row else {}, self.store.next_revision(kind, identity, revision)
        if self._exceeds_window(kind, [{**old, "id": identity, "revision": saved, "data": data}]):
            raise StudioError("record_window_limit", f"Saving this record would take the {kind} catalog past the "
                              f"8 MiB browser window. Remove {kind} records you no longer need in Library, "
                              "or shorten one, then save again.", 413)

    def _exceeds_window(self, kind: str, values: list[dict[str, Any]]) -> bool:
        """Whether writing these records grows a kind's catalog past the browser window.

        The browser counts each record as compact UTF-8 JSON plus one byte, and
        two for the array. Stored JSON escapes non-ASCII text, so its size is an
        upper bound; count exactly only when that bound is past. A catalog
        already past the window still takes writes that do not grow it.
        """
        written = {value["id"] for value in values}
        stored = self.store.db.execute("SELECT id,length(CAST(document AS BLOB)) FROM objects WHERE kind=?", (kind,))
        bound = 2 + sum(size + 1 for identity, size in stored if identity not in written)
        if bound + sum(len(canonical(value).encode()) + 1 for value in values) <= RECORD_WINDOW_BYTES:
            return False
        sizes = {identity: _browser_bytes(json.loads(document)) for identity, document in self.store.db.execute(
            "SELECT id,document FROM objects WHERE kind=?", (kind,))}
        before = 2 + sum(sizes.values())
        after = before - sum(sizes.get(identity, 0) for identity in written) + sum(map(_browser_bytes, values))
        return after > RECORD_WINDOW_BYTES and after > before

    def _check_import_window(self, changes: list[dict[str, Any]]) -> None:
        """Refuse an import that would take any kind's catalog past the browser window."""
        for kind in sorted({change["kind"] for change in changes if change["action"] != "skip"}):
            values = [self._imported(change) for change in changes if change["kind"] == kind and change["action"] != "skip"]
            if self._exceeds_window(kind, values):
                raise StudioError("record_window_limit", f"Importing this library would take the {kind} catalog past "
                                  f"the 8 MiB browser window, so no records were imported. Import fewer {kind} "
                                  f"records, or shorten or remove {kind} records here first.", 413)

    def page(self, kind: str, query: dict[str, str]) -> dict[str, Any]:
        if kind not in RECORD_KINDS or set(query) - {"project_id", "offset", "limit"}:
            raise StudioError("record_kind", "Unknown record kind or filter.")
        try:
            offset, limit = int(query.get("offset", "0")), int(query.get("limit", "100"))
        except ValueError as exc:
            raise StudioError("library_page", "Offset and limit must be integers.") from exc
        if not 0 <= offset <= RECORD_LIMIT or not 1 <= limit <= 200:
            raise StudioError("library_page", "Offset must be 0-2000 and page size 1-200.")
        project = query.get("project_id")
        clauses, params = ["kind=?"], [kind]
        if project:
            bounded_key(project, "project id")
            if kind == "projects":
                clauses.append("id=?")
                params.append(project)
            else:
                clauses.append(in_project("$.data"))
                params.extend([project, project])
        records: list[dict[str, Any]] = []
        size, more = 2, False
        with self.store.lock, closing(self.store.db.execute(
                "SELECT document FROM objects WHERE " + " AND ".join(clauses) +  # noqa: S608
                " ORDER BY updated DESC,id LIMIT ? OFFSET ?", [*params, limit + 1, offset])) as cursor:
            for row in cursor:
                if len(records) == limit:
                    more = True
                    break
                record = json.loads(row[0])
                record_size = _browser_bytes(record)
                if size + record_size > PAGE_BYTES:
                    if not records:
                        raise StudioError("library_page_limit", "This record exceeds the 8 MiB library page budget.", 413)
                    more = True
                    break
                records.append(record)
                size += record_size
        return {"records": records, "next_offset": offset + len(records) if more else None}

    def export(self, project: str | None = None) -> dict[str, Any]:
        return export_library(self.store, project, byte_limit=MAX_LIBRARY_BYTES)

    def preview(self, request: dict[str, Any]) -> dict[str, Any]:
        document = object_value(request.get("library"), "library")
        if len(canonical(document).encode()) > MAX_LIBRARY_BYTES:
            raise StudioError("library_limit", "Library imports are limited to 4 MiB.", 413)
        if document.get("format", FORMAT) != FORMAT or str(document.get("schema_version", "")).split(".")[0] != "1":
            raise StudioError("library_schema", "This library format or schema version is unsupported.")
        records = object_value(document.get("records"), "library records")
        if set(records) - RECORD_KINDS:
            raise StudioError("library_kind", "Library contains an unsupported record kind.")
        mode = request.get("mode", "merge")
        if not isinstance(mode, str) or mode not in {"merge", "copy"}:
            raise StudioError("library_mode", "Choose merge or copy import.")
        choices = object_value(request.get("choices", {}), "conflict choices")
        rows: list[dict[str, Any]] = []
        identities: set[tuple[str, str]] = set()
        mappings: dict[str, dict[str, str]] = {kind: {} for kind in RECORD_KINDS}
        for kind, collection in records.items():
            if not isinstance(collection, list) or len(collection) > RECORD_LIMIT:
                raise StudioError("library_records", "Each record collection must be an array of at most 2000 records.")
            for raw in collection:
                row = object_value(raw, "library record")
                identity = bounded_key(row.get("id"), "record id")
                if (kind, identity) in identities:
                    raise StudioError("library_identity", "Duplicate record identity in import.")
                identities.add((kind, identity))
                object_value(row.get("data"), "record data")
                if mode == "copy":
                    mappings[kind][identity] = identifier()
                rows.append({"kind": kind, "record": deepcopy(row)})
        changes, conflicts = [], []
        with self.store.lock:
            for row in rows:
                kind, record = row["kind"], row["record"]
                identity = mappings[kind].get(record["id"], record["id"])
                data = _remap(record["data"], mappings["projects"], mappings["styles"])
                if kind == "experiments" and data.get("grid_id"):
                    grid_id = bounded_key(data["grid_id"], "grid id")
                    try:
                        self.store.get("grid_runs", grid_id)
                    except StudioError as exc:
                        if exc.code != "not_found":
                            raise
                        data["grid_source"] = {"state": "unavailable", "grid_id": grid_id,
                                               "reason": "source_grid_missing"}
                members = project_ids(data)
                if kind == "projects" and members:
                    raise StudioError("project_membership", "Projects cannot be nested as library members.")
                try:
                    current = self.store.get(kind, identity)
                except StudioError as exc:
                    if exc.code != "not_found":
                        raise
                    current = None
                incoming = record_values(record, data=data)
                existing_values = record_values(current) if current is not None else None
                if current is None:
                    action = "create"
                elif same_json(existing_values, incoming):
                    action = "skip"
                else:
                    action = "conflict"
                key = kind + ":" + record["id"]
                choice = choices.get(key)
                if choice is not None:
                    if (not isinstance(choice, dict) or not isinstance(choice.get("action"), str)
                            or choice["action"] not in {"skip", "replace"}):
                        raise StudioError("library_choice", "Conflict choices must select skip or replace with a revision.")
                    if (current is None or type(choice.get("revision")) is not int
                            or choice["revision"] != current["revision"]):
                        raise StudioError("revision_conflict", "Conflict resolution is stale; review the current library.", 409)
                    action = choice["action"]
                change = {"kind": kind, "id": identity, "source_id": record["id"], **incoming,
                          "action": action, "revision": current["revision"] if current else 0}
                if choice is not None and action == "skip":
                    change["explicit_skip"] = True
                changes.append(change)
                if action == "conflict" and current is not None and existing_values is not None:
                    show_extensions = existing_values["extensions"] or incoming["extensions"]
                    conflicts.append({"key": key, "kind": kind, "id": identity, "revision": current["revision"],
                                      "current": existing_values if show_extensions else current["data"],
                                      "incoming": incoming if show_extensions else data})
            for kind in RECORD_KINDS:
                count = self.store.db.execute("SELECT count(*) FROM objects WHERE kind=?", (kind,)).fetchone()[0]
                if count + sum(row["kind"] == kind and row["action"] == "create" for row in changes) > RECORD_LIMIT:
                    raise StudioError("record_limit", f"Importing this library would take the {kind} records past the "
                                      f"{RECORD_LIMIT} Studio keeps, so no records were imported. Import fewer {kind} "
                                      f"records, or remove {kind} records here first.", 409)
            self._check_import_window(changes)
            missing = self._missing_projects(changes)
            references = document.get("artifact_references", [])
            if not isinstance(references, list) or len(references) > RECORD_LIMIT:
                raise StudioError("library_references", "Artifact references must be a bounded array.")
            retained_references = []
            for raw in references:
                reference = _remap(object_value(raw, "artifact reference"), mappings["projects"])
                identity = bounded_key(reference.get("id"), "artifact id")
                # Only a reference that needs repair is retained, once, in the
                # repair list. One that resolves is the local artifact itself.
                retained = {"artifact_id": identity, "reference": portable_reference(reference),
                            "project_ids": project_ids(reference)}
                try:
                    artifact = self.store.get("artifacts", identity)
                except StudioError as exc:
                    if exc.code != "not_found":
                        raise
                    missing.append({**retained, "reason": "source_artifact_missing"})
                else:
                    if project_ids(reference) != project_ids(artifact):
                        missing.append({**retained, "reason": "source_membership_review"})
            for change in changes:
                if change["action"] == "skip":  # nothing of it is written, so it leaves nothing to repair
                    continue
                data = change["data"]
                draft = data.get("draft", {})
                assets = ([data["selected_artifact_id"]] if data.get("selected_artifact_id") else [])
                parents = draft.get("parent_artifact_ids", []) if isinstance(draft, dict) else []
                jobs = data.get("active_job_ids", [])
                if not isinstance(parents, list) or not isinstance(jobs, list):
                    raise StudioError("library_references", "Record references must be arrays.")
                assets += parents
                grid_ids = [data["grid_id"]] if change["kind"] == "experiments" and data.get("grid_id") else []
                for kind, reference_ids in (("artifacts", assets), ("jobs", jobs), ("grid_runs", grid_ids)):
                    for identity in reference_ids:
                        bounded_key(identity, "reference id")
                        try:
                            self.store.get(kind, identity)
                        except StudioError as exc:
                            if exc.code != "not_found":
                                raise
                            missing.append({"kind": kind, "id": identity, "project_ids": project_ids(data),
                                            "reason": "source_reference_missing"})
        preserved_metadata = document.get("import_metadata", [])
        preserved_references = document.get("unresolved_references", [])
        if any(not isinstance(rows, list) or len(rows) > RECORD_LIMIT
               for rows in (preserved_metadata, preserved_references)):
            raise StudioError("library_metadata", "Preserved metadata and references must be bounded arrays.")
        metadata_rows = []
        for raw in preserved_metadata:
            row = _remap(object_value(raw, "preserved metadata"), mappings["projects"])
            object_value(row.get("data"), "preserved metadata data")
            metadata_rows.append({**{key: value for key, value in row.items() if key != "id"},
                                  "project_ids": project_ids(row)})
        for raw in preserved_references:
            row = _remap(object_value(raw, "preserved reference"), mappings["projects"])
            if isinstance(row.get("reference"), dict):
                row["reference"] = portable_reference(_remap(row["reference"], mappings["projects"]))
            retained_references.append({key: value for key, value in row.items() if key != "id"})
        metadata = {key: deepcopy(value) for key, value in document.items()
                    if key not in {"format", "schema_version", "records", "artifact_references",
                                   "import_metadata", "unresolved_references"}}
        # Only unambiguous IDs belong in the legacy flat lookup. Typed IDs
        # remain authoritative when two collections use the same source ID.
        occurrences = Counter(key for mapping in mappings.values() for key in mapping)
        plan = {"id": identifier(), "mode": mode, "changes": changes, "conflicts": conflicts,
                "repair_list": missing, "references": retained_references, "metadata": metadata,
                "metadata_rows": metadata_rows,
                "project_ids": sorted({project for row in changes for project in
                                       ([row["id"]] if row["kind"] == "projects" else project_ids(row["data"]))}),
                "id_mapping": {key: value for mapping in mappings.values() for key, value in mapping.items()
                               if occurrences[key] == 1},
                "typed_id_mapping": mappings,
                "ready": not conflicts, "created_at": timestamp(), "expires_at": timestamp() + 600}
        with self.store.lock, self.store.transaction():
            plan["dropped"] = {kind: len(rows) for kind, rows in
                               displaced(self.store, plan, AUXILIARY_LIMIT, AUXILIARY_BYTES).items()}
            plan["digest"] = digest(plan)
            self.store.db.execute("DELETE FROM objects WHERE kind='library_previews' "
                                  "AND json_extract(document,'$.expires_at') < ?", (timestamp(),))
            self._check_capacity("library_previews", [plan], PREVIEW_LIMIT, PREVIEW_BYTES)
            self.store._put("library_previews", plan, 1)
        return plan

    def apply(self, request: dict[str, Any]) -> dict[str, Any]:
        key = request.get("idempotency_key")
        with self.store.lock, self.store.transaction():
            existing = self.store.request("library_imports", key, request)
            if existing is not None:
                return existing
            try:
                plan = self.store.get("library_previews", request.get("preview_id", ""))
            except StudioError as exc:
                if exc.code != "not_found":
                    raise
                raise StudioError("library_preview", "Import review is unavailable; review the library again.", 409) from exc
            if request.get("confirmed") is not True or request.get("digest") != plan["digest"]:
                raise StudioError("library_confirmation", "Confirm this exact reviewed library import.", 409)
            if not plan["ready"] or plan["expires_at"] < timestamp():
                raise StudioError("library_preview", "Resolve conflicts and review a current import plan.", 409)
            for change in plan["changes"]:
                # Older reviews used the same action for an automatic match and
                # a deliberate Keep. Only a validated choice can skip a difference.
                compare = change["action"] == "skip" and change.get("explicit_skip") is not True
                row = self.store.db.execute(
                    "SELECT revision, CASE WHEN ? THEN document END FROM objects WHERE kind=? AND id=?",
                    (compare, change["kind"], change["id"])).fetchone()
                if type(change["revision"]) is not int or (row[0] if row else 0) != change["revision"]:
                    raise StudioError("revision_conflict", "Library changed after review; no records were imported.", 409)
                if compare:
                    incoming = {"data": change["data"], "extensions": change["extensions"]}
                    if row is None or not same_json(record_values(json.loads(row[1])), incoming):
                        raise StudioError("library_preview", "This review does not confirm whether to keep a differing "
                                          "record. No records were imported.", 409)
            # A project removed, or older rows added, since the review would have shown in it.
            leaving = displaced(self.store, plan, AUXILIARY_LIMIT, AUXILIARY_BYTES)
            reviewed = {(row["kind"], row["id"], row["project_id"]) for row in plan["repair_list"]
                        if row["reason"] == "project_missing"}
            if (any((row["kind"], row["id"], row["project_id"]) not in reviewed
                    for row in self._missing_projects(plan["changes"]))
                    or any(len(rows) > plan.get("dropped", {}).get(kind, 0) for kind, rows in leaving.items())):
                raise StudioError("revision_conflict", "Library changed after review; no records were imported.", 409)
            identity = identifier()
            result = {"id": identity, "state": "succeeded", "created_at": timestamp(),
                      "imported": sum(change["action"] in {"create", "replace"} for change in plan["changes"]),
                      "repair_list": plan["repair_list"], "id_mapping": plan["id_mapping"],
                      "typed_id_mapping": plan["typed_id_mapping"],
                      "dropped": {kind: len(rows) for kind, rows in leaving.items()}}
            # Receipts are never evicted: an old idempotency key must continue
            # to reconcile even when new imports reach the storage budget.
            self._check_capacity("library_imports", [result], IMPORT_LIMIT, IMPORT_BYTES)
            counts = {kind: self.store.db.execute("SELECT count(*) FROM objects WHERE kind=?", (kind,)).fetchone()[0]
                      for kind in RECORD_KINDS}
            # The catalog may have grown since the review; check before any write.
            self._check_import_window(plan["changes"])
            for change in plan["changes"]:
                if change["action"] == "skip":
                    continue
                kind = change["kind"]
                if change["revision"] == 0:
                    counts[kind] += 1
                    if counts[kind] > RECORD_LIMIT:
                        raise StudioError("record_limit", "Library grew after review; no records were imported.", 409)
                value = self._imported(change)
                self.store._put(kind, value, value["revision"])
                self.store._event("record.saved", change["id"], {"record_kind": kind, "revision": value["revision"]})
            for kind, values in auxiliary_rows(plan).items():
                self.store.db.executemany("DELETE FROM objects WHERE kind=? AND id=?", [(kind, row) for row in leaving[kind]])
                for value in values:
                    self.store._put(kind, value, 1)
            self.store._put("library_imports", result, 1)
            self.store.db.execute("INSERT INTO requests VALUES (?,?,?,?)", (bounded_key(key), digest(request), "library_imports", identity))
            self.store._event("library.imported", identity, {"imported": result["imported"]})
            return result

    def membership(self, artifact_id: str, request: dict[str, Any]) -> dict[str, Any]:
        if set(request) - {"project_ids", "revision"} or "project_ids" not in request:
            raise StudioError("project_membership", "Specify project_ids and the current membership revision.")
        members = project_ids(request)
        revision = request.get("revision")
        if type(revision) is not int or revision < 0:
            raise StudioError("revision", "Artifact membership needs its current revision.")
        with self.store.lock, self.store.transaction():
            require_projects(self.store, members)
            artifact = self.store.get("artifacts", artifact_id)
            if artifact.get("membership_revision", 0) != revision:
                raise StudioError("revision_conflict", "Artifact membership changed; reload before saving.", 409)
            value = {**artifact, "project_ids": members, "membership_revision": revision + 1}
            self.store._put("artifacts", value, 1)
            self.store._event("artifact.membership", artifact_id, {"project_ids": members, "revision": revision + 1})
            return value
