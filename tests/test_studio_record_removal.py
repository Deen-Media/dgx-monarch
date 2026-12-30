"""Saved records can be removed by their owner, which is the way back under both record limits."""
from __future__ import annotations

import asyncio

import pytest

from dgx_monarch.studio import library as library_module
from dgx_monarch.studio.contracts import RECORD_KINDS, RECORD_LIMIT, StudioError, browser_json
from dgx_monarch.studio.experiments import GridExperiments
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.library import Library
from dgx_monarch.studio.store import Store
from test_studio_execution import Driver, grid_request
from test_studio_library_http import companion


@pytest.fixture
def library(tmp_path):
    store = Store(tmp_path / "state")
    yield Library(store)
    store.close()


def refused(action, *args, **kwargs):
    with pytest.raises(StudioError) as caught:
        action(*args, **kwargs)
    return caught.value


def test_removing_one_record_makes_room_at_the_record_limit(tmp_path):
    async def scenario():
        async with companion(tmp_path) as (store, browser, _headers, request):
            with store.lock, store.transaction():
                for index in range(RECORD_LIMIT):
                    store._put("styles", {"id": f"style-{index}", "revision": 1, "data": {"name": str(index)}}, 1)
            new = {"revision": 0, "data": {"name": "One more"}}
            full = await request("PUT", "/records/styles/new", expected=409, json=new)
            assert full["error"]["code"] == "record_limit"
            assert "Remove styles records you no longer need in Library" in full["error"]["message"]
            assert (await browser.delete("/api/v1/records/styles/style-7", json={"revision": 1})).status == 401
            removed = await request("DELETE", "/records/styles/style-7", json={"revision": 1})
            assert removed == {"id": "style-7", "revision": 1, "removed": True}
            event = store.events(store.events()["latest_cursor"] - 1)["events"][-1]
            assert (event["kind"], event["entity_id"]) == ("record.removed", "style-7")
            assert event["data"] == {"record_kind": "styles", "revision": 1}
            assert (await request("PUT", "/records/styles/new", json=new))["revision"] == 1
            again = await request("DELETE", "/records/styles/style-7", expected=404, json={"revision": 1})
            assert again["error"]["code"] == "not_found"
    asyncio.run(scenario())


def test_removing_a_record_makes_room_in_the_browser_window(library, monkeypatch):
    content = {"name": "Full graph", "draft": {"workflow": {"1": {"text": "x" * 400}}}}
    first = library.save("presets", "first", content, 0)
    monkeypatch.setattr(library_module, "RECORD_WINDOW_BYTES", 2 * len(browser_json(first)) - 100)
    error = refused(library.save, "presets", "second", content, 0)
    assert (error.code, error.status) == ("record_window_limit", 413)
    assert "Remove presets records you no longer need in Library" in str(error)
    # The page's Edit keeps a preset's content, so a shorter name alone does not make room.
    library.save("presets", "first", {**content, "name": "F"}, 1)
    assert refused(library.save, "presets", "second", content, 0).code == "record_window_limit"
    library.store.delete_record("presets", "first", 2)
    assert library.save("presets", "second", content, 0)["revision"] == 1


def test_only_the_revision_its_owner_saw_is_removed(library):
    library.save("sessions", "session", {"name": "First"}, 0)
    library.save("sessions", "session", {"name": "Newer"}, 1)
    delete = library.store.delete_record
    stale = refused(delete, "sessions", "session", 1)
    assert (stale.code, stale.status) == ("revision_conflict", 409)
    for revision in (None, True, -1, "2"):
        assert refused(delete, "sessions", "session", revision).code == "revision"
    # Jobs, outputs and receipts are not saved records, so no revision removes one.
    library.store.create("jobs", {"id": "job", "state": "succeeded", "submission": {}})
    assert refused(delete, "jobs", "job", 1).code == "record_kind"
    assert library.store.get("sessions", "session")["data"] == {"name": "Newer"}
    assert delete("sessions", "session", 2)["removed"] is True
    # A form that still edits the removed record is told so, not that a newer version exists.
    gone = refused(library.save, "sessions", "session", {"name": "Late"}, 2)
    assert gone.code == "revision_conflict" and "no longer in the library" in str(gone)


@pytest.mark.parametrize("made_again", ["saved", "imported"])
def test_a_record_made_again_goes_on_from_the_removed_revision(library, made_again):
    library.save("styles", "style", {"name": "Old"}, 0)
    # One page still lists revision 1 while another removes the style and brings an edited one back.
    library.store.delete_record("styles", "style", 1)
    if made_again == "saved":
        library.save("styles", "style", {"name": "New"}, 0)
    else:
        plan = library.preview({"library": {"schema_version": "1.0", "records": {
            "styles": [{"id": "style", "revision": 1, "data": {"name": "New"}}]}}})
        library.apply({"preview_id": plan["id"], "digest": plan["digest"], "confirmed": True, "idempotency_key": "import"})
    for action in (lambda: library.store.delete_record("styles", "style", 1),
                   lambda: library.save("styles", "style", {"name": "Late edit"}, 1)):
        assert refused(action).code == "revision_conflict"
    assert library.store.get("styles", "style") == {"id": "style", "revision": 2, "data": {"name": "New"}}
    assert library.store.delete_record("styles", "style", 2)["removed"] is True
    assert library.save("styles", "style", {"name": "Third"}, 0)["revision"] == 3
    # Another id, and the same id of another kind, start at 1 as before.
    assert library.save("styles", "other", {"name": "Other"}, 0)["revision"] == 1
    assert library.save("presets", "style", {"name": "Preset"}, 0)["revision"] == 1


@pytest.mark.parametrize("kind", sorted(RECORD_KINDS - {"projects"}))
@pytest.mark.parametrize("named", [
    {"project_ids": ["other", "project"]}, {"project_id": "project"},
    {"project_id": "", "draft": {"project_id": "project"}},
], ids=["members", "legacy", "draft"])
def test_a_project_a_record_still_names_is_kept(library, kind, named):
    for project in ("project", "other"):
        library.save("projects", project, {"name": project}, 0)
    with library.store.lock, library.store.transaction():
        # As an import or an older companion stored it, without the member list a save adds.
        library.store._put(kind, {"id": "member", "revision": 1, "data": named}, 1)
    error = refused(library.store.delete_record, "projects", "project", 1)
    assert (error.code, error.status) == ("project_in_use", 409)
    assert "(saved records: 1, outputs: 0)" in str(error)
    # The Library filter reads membership by the same rule.
    assert [row["id"] for row in library.page(kind, {"project_id": "project"})["records"]] == ["member"]
    library.store.delete_record(kind, "member", 1)
    assert library.store.delete_record("projects", "project", 1)["removed"] is True
    assert [row["id"] for row in library.store.all("projects")] == ["other"]


def test_an_input_file_an_earlier_build_recorded_does_not_keep_its_project(library):
    """Gallery does not show that row, so nobody could take it out of the project."""
    library.save("projects", "project", {"name": "project"}, 0)
    row = {"project_id": "project", "filename": "driving.mp4", "type": "input"}
    library.store.create("artifacts", {**row, "id": "old", "job_id": "job"})
    library.store.create("artifacts", {**row, "id": "upload", "job_id": None})  # an upload is shown, and counts
    error = refused(library.store.delete_record, "projects", "project", 1)
    assert "(saved records: 0, outputs: 1)" in str(error)
    library.membership("upload", {"project_ids": [], "revision": 0})
    assert library.store.delete_record("projects", "project", 1)["removed"] is True


def test_a_project_an_output_still_names_is_kept(library):
    store = library.store
    for project in ("project", "other"):
        library.save("projects", project, {"name": project}, 0)
    store.create("artifacts", {"id": "made", "project_id": "project"})
    store.create("artifacts", {"id": "moved", "project_id": "project", "project_ids": ["other"]})
    error = refused(store.delete_record, "projects", "project", 1)
    assert error.code == "project_in_use" and "(saved records: 0, outputs: 1)" in str(error)
    library.membership("made", {"project_ids": [], "revision": 0})
    store.delete_record("projects", "project", 1)
    # Naming the removed project again is refused by its name.
    for error in (refused(library.membership, "made", {"project_ids": ["project"], "revision": 1}),
                  refused(library.save, "styles", "style", {"project_ids": ["project"]}, 0)):
        assert (error.code, error.status) == ("not_found", 404)
        assert str(error).startswith("Project project is not in this library.")


def test_a_saved_draft_cannot_put_new_jobs_in_the_removed_project(library):
    library.save("projects", "project", {"name": "Project"}, 0)
    draft = {**grid_request()["draft"], "project_id": "project"}
    library.save("presets", "preset", {"name": "Preset", "project_ids": ["project"], "draft": draft}, 0)
    # What Edit in Library sends: the membership changes and the saved draft stays as it was.
    library.save("presets", "preset", {"name": "Preset", "project_ids": [], "draft": draft}, 1)
    library.store.delete_record("projects", "project", 1)
    loaded = library.store.get("presets", "preset")["data"]["draft"]
    assert loaded["project_id"] == "project"
    jobs = Jobs(library.store, Driver())
    text = "Project project is not in this library. Choose a listed project, or none."
    error = refused(lambda: asyncio.run(jobs.preview(loaded)))
    assert (error.code, error.status, str(error)) == ("not_found", 404, text)
    grid = asyncio.run(GridExperiments(jobs).preview({**grid_request(), "draft": loaded}))
    assert grid["ready"] is False
    assert {tuple(cell["errors"]) for cell in grid["cells"]} == {(text,)}
    assert library.store.all("previews") == []
    assert asyncio.run(jobs.preview({**loaded, "project_id": ""}))["project_id"] == ""


def test_a_job_or_grid_reviewed_before_the_removal_keeps_its_project(library):
    """Like a job accepted by then, it runs, and its output names the removed project."""
    async def scenario():
        library.save("projects", "project", {"name": "Project"}, 0)
        jobs = Jobs(library.store, Driver())
        grids = GridExperiments(jobs)
        draft = {**grid_request()["draft"], "project_id": "project"}
        job, grid = await jobs.preview(draft), await grids.preview({**grid_request(), "draft": draft})
        library.store.delete_record("projects", "project", 1)
        jobs.submit({"preview_id": job["id"], "idempotency_key": "job"})
        grids.submit({"preview_id": grid["id"], "idempotency_key": "grid"})
        await asyncio.gather(*jobs.tasks)
        rows = library.store.all("jobs")
        assert [(row["state"], row["submission"]["project_id"]) for row in rows] == [("queued", "project")] * 5
    asyncio.run(scenario())


def test_an_import_reviewed_before_a_removal_is_refused_whole(library):
    library.save("projects", "project", {"name": "Project"}, 0)
    library.save("styles", "style", {"name": "Style"}, 0)
    document = {"schema_version": "1.0", "records": {
        "sessions": [{"id": "session", "data": {"project_ids": ["project"]}}],
        "styles": [{"id": "style", "data": {"name": "Style"}}]}}

    def reviewed(key):
        plan = library.preview({"library": document})
        return {"preview_id": plan["id"], "digest": plan["digest"], "confirmed": True, "idempotency_key": key}
    before = reviewed("before")
    library.store.delete_record("projects", "project", 1)
    error = refused(library.apply, before)
    assert error.code == "revision_conflict" and "no records were imported" in str(error)
    assert library.store.all("sessions") == [] and library.store.all("library_imports") == []
    # A new review lists the missing project, and an import of it goes through.
    after = reviewed("after")
    missing = library.store.get("library_previews", after["preview_id"])["repair_list"]
    assert [row["reason"] for row in missing] == ["project_missing"]
    library.store.delete_record("styles", "style", 1)
    assert refused(library.apply, after).code == "revision_conflict"
    assert library.apply(reviewed("last"))["imported"] == 2


def test_a_grid_axis_names_the_style_that_was_removed(tmp_path):
    store = Store(tmp_path / "state")
    try:
        library = Library(store)
        library.save("styles", "kept", {"name": "Kept", "prompt": "{prompt}, ink"}, 0)
        library.save("styles", "gone", {"name": "Gone", "prompt": "{prompt}, oil"}, 0)
        store.delete_record("styles", "gone", 1)
        request = grid_request()
        request["draft"]["style_bindings"] = {"prompt": "root:1:text"}
        request["axes"] = [{"name": "styles", "values": [["kept"], ["gone"]]}]
        preview = asyncio.run(GridExperiments(Jobs(store, Driver())).preview(request))
        assert preview["ready"] is False
        assert [cell["errors"] for cell in preview["cells"]] == [
            [], ["Style gone is not in this library. Choose listed styles for this axis."]]
    finally:
        store.close()
