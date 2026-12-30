"""Every file a job saved is listed as an output or named on the job."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dgx_monarch.studio.grid_views import live_view
from dgx_monarch.studio.history import page_artifacts, page_jobs
from dgx_monarch.studio.job_artifacts import import_artifacts
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.store import Store
from dgx_monarch.studio.wire_records import snapshot_rows

DATED = "%date:yyyy-MM-dd%"


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


def saved_job(store, state="running"):
    return store.create("jobs", {"id": "job", "state": state, "prompt_id": "prompt", "created_at": 1,
                                 "submission": {"effective": {}, "requested": {}, "digest": "digest"}})


def listed(store):
    return {row["filename"]: row for row in store.all("artifacts")}


@pytest.mark.parametrize("descriptor", [
    {"filename": DATED + "_00001_.png"}, {"filename": "a_00001_.png", "subfolder": DATED},
    {"filename": "16:9_00001_.png", "subfolder": "ratio 16:9/tests"},
])
def test_an_output_whose_name_or_folder_holds_a_colon_is_listed(store, descriptor):
    """ComfyUI's page, not its server, fills in a date token, so a graph sent by Studio saves the token as it is."""
    saved_job(store)
    import_artifacts(store, "job", {"9": {"images": [{**descriptor, "type": "output"}]}})
    [artifact] = store.all("artifacts")
    assert {key: artifact[key] for key in descriptor} == descriptor
    assert "skipped_outputs" not in store.get("jobs", "job")


@pytest.mark.parametrize(("suffix", "kind"), [("mkv", "video"), ("avif", "image"), ("exr", "image")])
def test_each_format_comfyui_saves_pictures_and_video_in_is_listed(store, suffix, kind):
    saved_job(store)
    import_artifacts(store, "job", {"9": {"images": [{"filename": "v_00001_." + suffix, "type": "output"}]}})
    assert {name: row["kind"] for name, row in listed(store).items()} == {"v_00001_." + suffix: kind}


def test_a_video_reported_under_comfyuis_own_key_is_listed(store):
    saved_job(store)
    import_artifacts(store, "job", {"9": {"video": [{"filename": "v.mp4", "type": "output"}]}})
    assert listed(store)["v.mp4"]["kind"] == "video"


def test_an_image_no_browser_draws_is_stored_before_the_others(store, monkeypatch):
    """The viewer shows the output stored last, so a PNG beside an EXR stays the one it shows."""
    order = []
    create = store.create
    monkeypatch.setattr(store, "create", lambda kind, value: order.append(value.get("filename")) or create(kind, value))
    saved_job(store)
    order.clear()
    import_artifacts(store, "job", {"8": {"images": [{"filename": "a.png"}, {"filename": "b.png"}]},
                                    "9": {"images": [{"filename": "c.exr"}, {"filename": "d.EXR"}]}})
    assert order == ["c.exr", "d.EXR", "a.png", "b.png"]


def test_a_saved_picture_is_listed_whatever_key_its_node_reports_it_under(store, monkeypatch):
    """What a node reports as its images is still stored last, so the viewer ends on it."""
    order = []
    create = store.create
    monkeypatch.setattr(store, "create", lambda kind, value: order.append(value.get("filename")) or create(kind, value))
    saved_job(store)
    order.clear()
    result = {"filename": "result.png", "type": "output"}
    import_artifacts(store, "job", {
        "8": {"images": [result], "files": [result], "masks": [{"filename": "mask.png", "type": "output"}],
              # The two sides of a comparison are previews.
              "a_images": [{"filename": "before.png", "type": "temp"}]},
        "9": {"result_video": [{"filename": "clip.mp4", "type": "output"}]}})
    assert order == ["mask.png", "clip.mp4", "result.png"]
    assert {name: row["kind"] for name, row in listed(store).items()} == {
        "result.png": "image", "mask.png": "image", "clip.mp4": "video"}
    assert "skipped_outputs" not in store.get("jobs", "job")


def test_a_file_reported_under_two_keys_is_one_unlisted_file(store):
    saved_job(store)
    sound = {"filename": "a.flac", "subfolder": "audio", "type": "output"}
    import_artifacts(store, "job", {"7": {"audio": [sound], "files": [sound]}})
    assert store.get("jobs", "job")["skipped_outputs"]["count"] == 1


def test_a_saved_file_studio_does_not_list_is_named_on_the_job_with_its_reason(store):
    saved_job(store)
    import_artifacts(store, "job", {
        "5": {"images": [{"filename": "kept.png", "type": "output"},
                         {"filename": "blake3:a.png", "subfolder": "odd", "type": "output"},
                         {"filename": "drawing.svg", "type": "output"}, "not a file", {"filename": 7}, {"filename": ""}]},
        # Previews in the temporary store are no saved files.
        "6": {"audio": [{"filename": "preview.flac", "type": "temp"}], "text": ["words"], "animated": [True]},
        "7": {"audio": [{"filename": "sound_00001_.flac", "subfolder": "audio", "type": "output"}]},
    })
    assert set(listed(store)) == {"kept.png"}
    skipped = store.get("jobs", "job")["skipped_outputs"]
    assert skipped["files"] == [
        {"node_id": "5", "filename": "blake3:a.png", "subfolder": "odd",
         "reason": "Studio cannot open a file with this name or folder."},
        {"node_id": "5", "filename": "drawing.svg", "subfolder": "", "reason": "Studio lists images and videos only."},
        {"node_id": "7", "filename": "sound_00001_.flac", "subfolder": "audio",
         "reason": "Studio lists images and videos only."}]
    assert skipped["count"] == 3
    assert skipped["message"] == ("This job saved 3 files that Studio does not list, the first odd/blake3:a.png. "
                                  "They are where ComfyUI saved them.")
    # The page follows a job through its summary, so the record is there too.
    assert page_jobs(store, {})["items"][0]["skipped_outputs"] == skipped


def test_the_record_of_unlisted_files_is_bounded_and_keeps_the_count(store):
    saved_job(store)
    files = [{"filename": f"{index}.flac", "subfolder": "a\nb", "type": "output"} for index in range(40)]
    import_artifacts(store, "job", {"7": {"audio": files}})
    skipped = store.get("jobs", "job")["skipped_outputs"]
    assert skipped["count"] == 40 and len(skipped["files"]) == 32
    assert skipped["files"][0]["subfolder"] == "a b"


def test_one_unlisted_file_reads_as_one(store):
    saved_job(store)
    import_artifacts(store, "job", {"7": {"latents": [{"filename": "a.latent", "subfolder": "latents", "type": "output"}]}})
    assert store.get("jobs", "job")["skipped_outputs"]["message"] == (
        "This job saved a file that Studio does not list: latents/a.latent. It is where ComfyUI saved it.")


@pytest.mark.parametrize("state", ["running", "cancelled"])
def test_a_settled_job_keeps_the_record_beside_its_final_state(store, state):
    """The driver's history settles the job after its outputs are read, also one that already ended another way."""
    class History:
        history_limit = 200

        async def request(self, method, path, data=None):
            if path != "/history":
                return {"queue_running": [], "queue_pending": []}
            return {"prompt": {"prompt": [1, "prompt", {}, {}, []], "status": {
                "completed": True, "status_str": "success", "messages": []},
                "outputs": {"7": {"audio": [{"filename": "a.flac", "subfolder": "audio", "type": "output"}]}}}}

    saved_job(store, state=state)
    asyncio.run(Jobs(store, History()).reconcile())
    job = store.get("jobs", "job")
    assert job["state"] == ("succeeded" if state == "running" else state)
    assert [row["filename"] for row in job["skipped_outputs"]["files"]] == ["a.flac"]


def _graphs_with_load_video():
    root = Path(__file__).resolve().parents[1] / "example_workflows"
    for path in sorted(root.glob("dgx-monarch-*.json")):
        nodes = json.loads(path.read_text(encoding="utf-8")).get("nodes", [])
        given = [node["id"] for node in nodes if node["type"] == "LoadVideo"]
        saved = [node["id"] for node in nodes if node["type"] in {"SaveVideo", "SaveImage"}]
        if given:
            yield pytest.param(given, saved, id=path.stem)


@pytest.mark.parametrize("cached", [False, True], ids=["ran", "cached"])
@pytest.mark.parametrize(("given", "saved"), list(_graphs_with_load_video()))
def test_the_video_a_job_was_given_is_no_output_of_it(store, given, saved, cached):
    """ComfyUI's Load Video reports its own input file under images, and after every node that ran when it is cached."""
    assert saved
    saved_job(store)
    loads = {str(node): {"images": [{"filename": f"driving-{node}.mp4", "subfolder": "", "type": "input"}],
                         "animated": [True]} for node in given}
    saves = {str(node): {"images": [{"filename": f"render-{node}.mp4", "subfolder": "video", "type": "output"}],
                         "animated": [True]} for node in saved}
    import_artifacts(store, "job", {**saves, **loads} if cached else {**loads, **saves})
    assert set(listed(store)) == {f"render-{node}.mp4" for node in saved}
    assert "skipped_outputs" not in store.get("jobs", "job")


def test_a_preview_in_the_temporary_store_stays_an_intermediate_output(store):
    saved_job(store)
    import_artifacts(store, "job", {"4": {"images": [{"filename": "seen.png", "type": "temp"}]},
                                    "5": {"clips": [{"filename": "given.mp4", "type": "input"}]}})
    assert {name: row["intermediate"] for name, row in listed(store).items()} == {"seen.png": True}


def test_an_input_file_an_earlier_build_recorded_is_not_listed_as_an_output(store):
    """The uploaded input beside it belongs to no job, and a live preview names no store: both stay."""
    saved_job(store)
    import_artifacts(store, "job", {"9": {"images": [{"filename": "render.mp4", "type": "output"}]}}, completed_at=5)
    [render] = store.all("artifacts")
    store.create("artifacts", {**render, "id": "old", "filename": "driving.mp4", "type": "input"})
    store.create("artifacts", {"id": "upload", "filename": "driving.mp4", "type": "input", "kind": "input", "job_id": None})
    store.create("artifacts", {"id": "live", "kind": "image", "job_id": "job", "source": "live_preview",
                               "intermediate": True})
    rows, omitted = snapshot_rows(store)
    assert {row["id"] for row in rows["artifacts"]} == {render["id"], "upload", "live"}
    assert not omitted.get("artifacts")
    assert {row["id"] for row in page_artifacts(store, {})["items"]} == {render["id"], "upload", "live"}
    assert [row["id"] for row in page_artifacts(store, {"job_id": "job", "intermediate": "false"})["items"]] == [render["id"]]
    [cell] = live_view(store, {"id": "grid", "cells": [{"job_id": "job", "attempts": ["job"]}]})["cells"]
    assert set(cell["artifact_ids"]) == {render["id"], "live"}
    assert store.get("artifacts", "old")["filename"] == "driving.mp4"  # what names it can still open it
