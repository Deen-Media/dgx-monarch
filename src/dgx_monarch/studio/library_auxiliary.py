"""What imports leave beside the records: references that need repair, and fields Studio does not know.

Only an export reads these rows. They describe a library and never block one:
an import whose new rows do not fit takes the place of the oldest stored ones,
and its review says how many. Each import receipt keeps its own repair list.
"""
from __future__ import annotations

from typing import Any

from .contracts import StudioError, canonical, digest
from .store import Store

LABELS = {"library_references": "references that need repair", "library_metadata": "entries of fields Studio does not know"}


def auxiliary_rows(plan: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    metadata = list(plan["metadata_rows"])
    if plan["metadata"]:
        metadata.append({"data": plan["metadata"], "project_ids": plan["project_ids"]})
    # A reference under review appears bare in references and again with its
    # reason in the repair list. Keep one row per reference, with the reason.
    references: dict[str, dict[str, Any]] = {}
    for reference in plan["repair_list"] + plan["references"]:
        value = {key: value for key, value in reference.items() if key != "id"}
        if "id" in reference:
            value["source_id"] = reference["id"]
        identity = digest({key: item for key, item in value.items() if key != "reason"})
        if identity not in references or ("reason" in value and "reason" not in references[identity]):
            references[identity] = value
    return {kind: list({digest(row): {**row, "id": digest(row)} for row in rows}.values())
            for kind, rows in (("library_metadata", metadata), ("library_references", list(references.values())))}


def displaced(store: Store, plan: dict[str, Any], count_limit: int, byte_limit: int) -> dict[str, list[str]]:
    """The oldest stored rows of each kind that must leave for a plan's own rows, newest first.

    Call under the store transaction that stores the review or writes the rows.
    """
    result: dict[str, list[str]] = {}
    for kind, rows in auxiliary_rows(plan).items():
        new = {row["id"] for row in rows}
        count, size = len(new), sum(len(canonical(row).encode()) for row in rows)
        if count > count_limit or size > byte_limit:
            raise StudioError("library_limit", f"This library brings {count} {LABELS[kind]}, past the {count_limit} or "
                              f"{byte_limit / (1024 * 1024):g} MiB Studio keeps, so no records can be imported from it. "
                              "Export one project at a time, or move some outputs into another project before the export, "
                              "and import each file on its own.", 413)
        result[kind] = []
        for identity, length in store.db.execute("SELECT id,length(CAST(document AS BLOB)) FROM objects WHERE kind=? "
                                                 "ORDER BY updated DESC,id", (kind,)):
            if identity in new:
                continue
            count, size = count + 1, size + length
            if count > count_limit or size > byte_limit:
                result[kind].append(identity)
    return result
