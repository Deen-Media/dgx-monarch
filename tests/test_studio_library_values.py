"""Studio preserves JSON types and isolates project membership in library transactions."""

import sqlite3
from threading import RLock

import pytest

from dgx_monarch.studio import preview_storage
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.job_artifacts import import_artifacts
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.library import Library
from dgx_monarch.studio.store import Store


@pytest.fixture
def library():
    # Use the real storage methods without creating the state directory or database file.
    store = Store.__new__(Store)
    store.lock = RLock()
    store.swept_at = None
    store.db = sqlite3.connect(":memory:", isolation_level=None)
    try:
        store.db.row_factory = sqlite3.Row
        store.db.executescript("""
            CREATE TABLE objects (kind TEXT, id TEXT, revision INTEGER, document TEXT,
                                  updated REAL, PRIMARY KEY(kind,id));
            CREATE TABLE requests (key TEXT PRIMARY KEY, digest TEXT, kind TEXT, entity_id TEXT);
            CREATE TABLE events (cursor INTEGER PRIMARY KEY AUTOINCREMENT, document TEXT, size INTEGER);
        """)
        store.db.executescript(preview_storage.SCHEMA)
        yield Library(store)
    finally:
        store.close()


def _style(field, value):
    style = {"id": "style", "revision": 1, "data": {"name": "Ink"}}
    style[field] = {"nested": [{"flag": value}]}
    return style


def _apply(library, plan):
    return library.apply({"preview_id": plan["id"], "digest": plan["digest"],
                          "confirmed": True, "idempotency_key": "apply-style"})


@pytest.mark.parametrize("field", ["data", "extension"])
@pytest.mark.parametrize(("before", "after"), [(True, 1), (0, False), (False, 0), (1, True)])
def test_import_reviews_changes_between_boolean_and_number(library, field, before, after):
    original = _style(field, before)
    library.store.create("styles", original)
    incoming = {"library": {"schema_version": "1.0", "records": {"styles": [_style(field, after)]}}}
    review = library.preview(incoming)
    assert not review["ready"]
    assert [(item["key"], item["revision"]) for item in review["conflicts"]] == [("styles:style", 1)]
    with pytest.raises(StudioError) as refused:
        _apply(library, review)
    assert refused.value.code == "library_preview"
    unchanged = library.store.get("styles", "style")[field]["nested"][0]["flag"]
    assert type(unchanged) is type(before) and unchanged == before

    approved = library.preview({**incoming, "choices": {"styles:style": {"action": "replace", "revision": 1}}})
    assert _apply(library, approved)["imported"] == 1
    saved = library.store.get("styles", "style")
    assert saved["revision"] == 2
    flag = saved[field]["nested"][0]["flag"]
    assert type(flag) is type(after) and flag == after


def test_identical_extension_skips_but_an_approved_stale_replace_writes_nothing(library):
    original = _style("extension", True)
    library.store.create("styles", original)
    same = library.preview({"library": {"schema_version": "1.0", "records": {"styles": [original]}}})
    assert same["ready"] and same["changes"][0]["action"] == "skip"
    library.save("projects", "p", {"name": "Initial"}, 0)
    plan = library.preview({
        "library": {"schema_version": "1.0", "records": {"styles": [_style("extension", 1)], "projects": [library.store.get("projects", "p")]}},
        "choices": {"styles:style": {"action": "replace", "revision": 1}},
    })
    assert plan["ready"]
    library.save("projects", "p", {"name": "Changed"}, 1)
    with pytest.raises(StudioError) as refused:
        _apply(library, plan)
    assert refused.value.code == "revision_conflict"
    assert library.store.get("styles", "style")["extension"]["nested"][0]["flag"] is True
    assert library.store.all("library_imports") == []


def test_a_kept_record_leaves_nothing_to_repair(library):
    """The incoming record is not written, so its project and output are no gap of this library's."""
    mine = library.save("styles", "a", {"name": "mine"}, 0)
    incoming = {"schema_version": "1.0", "records": {"styles": [
        {"id": "a", "data": {"name": "theirs", "project_ids": ["gone"], "selected_artifact_id": "out-1"}}]}}
    gaps = {"project_missing", "source_reference_missing"}
    replaced = library.preview({"library": incoming, "choices": {"styles:a": {"action": "replace", "revision": 1}}})
    assert {row["reason"] for row in replaced["repair_list"]} == gaps
    kept = library.preview({"library": incoming, "choices": {"styles:a": {"action": "skip", "revision": 1}}})
    assert kept["repair_list"] == []
    receipt = _apply(library, kept)
    assert receipt["imported"] == 0 and receipt["repair_list"] == []
    assert library.store.get("styles", "a") == mine and library.store.all("library_references") == []


def _preview(library, **membership):
    schema = {"Text": {"input": {"required": {"text": ["STRING", {}]}}, "output": [], "output_node": True}}
    workflow = {"1": {"class_type": "Text", "inputs": {"text": "ink"}}}
    return Jobs(library.store, None).build_preview({"workflow": workflow, **membership}, schema=schema)


@pytest.mark.parametrize("project", [7, False, [], "two words"])
def test_malformed_membership_is_refused_before_saving_a_preview(library, project):
    with pytest.raises(StudioError) as refused:
        _preview(library, project_id=project)
    assert refused.value.status == 400
    assert refused.value.code in {"invalid_key", "project_membership"}
    assert library.store.all("previews") == []


@pytest.mark.parametrize("membership", [{}, {"project_id": None}, {"project_id": ""}])
def test_a_draft_can_have_no_project(library, membership):
    preview = _preview(library, **membership)
    assert library.store.get("previews", preview["id"])["project_id"] in (None, "")


def _output(library, job, submission):
    library.store.create("jobs", {"id": job, "state": "succeeded", "submission": submission})
    import_artifacts(library.store, job, {"1": {"images": [{"filename": "ink.png"}]}})


@pytest.mark.parametrize("legacy", [None, 7, "two words"])
def test_project_export_only_contains_matching_job_outputs(library, legacy):
    for project in ("p", "q"):
        library.save("projects", project, {"name": project}, 0)
        _output(library, project, _preview(library, project_id=project))
    if legacy is not None:
        # Recreate an already stored artifact even if new imports now sanitize old jobs.
        library.store.create("jobs", {"id": "old", "state": "succeeded", "submission": {"project_id": legacy}})
        library.store.create("artifacts", {"id": "old-output", "job_id": "old", "project_id": legacy})
    second = next(row for row in library.store.all("artifacts") if row["job_id"] == "q")
    if legacy is None:
        for project in ("p", "q"):
            assert [row["job_id"] for row in library.export(project)["artifact_references"]] == [project]
    library.membership(second["id"], {"project_ids": ["p"], "revision": 0})
    all_jobs = {row["job_id"] for row in library.export()["artifact_references"]}
    assert all_jobs == ({"p", "q", "old"} if legacy is not None else {"p", "q"})
    for project, expected in (("p", ["p", "q"]), ("q", [])):
        exported = library.export(project)
        assert [row["id"] for row in exported["records"]["projects"]] == [project]
        assert sorted(row["job_id"] for row in exported["artifact_references"]) == expected
