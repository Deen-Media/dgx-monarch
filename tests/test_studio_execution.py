"""Durable grid and driver observation regressions; all drivers are CPU fakes."""
from __future__ import annotations

import asyncio
import io
import json
import struct
from copy import deepcopy

import pytest
from PIL import Image

from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.experiments import GridExperiments
from dgx_monarch.studio.history import page_artifacts, page_jobs
from dgx_monarch.studio.job_artifacts import import_artifacts
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.live_preview import accept_preview, parse_frame, preview_frame
from dgx_monarch.studio.store import Store


class Driver:
    def __init__(self):
        self.calls = []
        self.queue = {"queue_running": [], "queue_pending": []}
        self.history = {}
        self.schema = {"Render": {"input": {"required": {
            "seed": ["INT", {"min": 0, "max": 100}], "steps": ["INT", {"min": 1, "max": 20}],
            "text": ["STRING", {}]}}, "output": [], "output_node": True}}

    async def request(self, method, path, data=None):
        self.calls.append((method, path, deepcopy(data)))
        if path == "/object_info":
            return self.schema
        if path == "/system_stats":
            return {"system": {"comfyui_version": "test-version", "argv": ["secret"]}}
        if path == "/prompt":
            identity = "prompt-" + str(len(self.calls))
            self.queue["queue_pending"].append([1, identity, data["prompt"], data["extra_data"]])
            return {"prompt_id": identity}
        if path == "/queue":
            return self.queue
        if path == "/history":
            return self.history
        return {}


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


def draft():
    return {"workflow": {"1": {"class_type": "Render", "inputs": {"seed": 5, "steps": 2, "text": "cat"}}},
            "values": {}, "seed_policy": "fixed", "operation": "image"}


def grid_request():
    return {"draft": draft(), "axes": [{"name": "root:1:steps", "values": [2, 3]},
                                        {"name": "root:1:text", "values": ["cat", "dog"]}],
            "seed_policy": "increment", "seed_binding": "root:1:seed", "base_seed": 7}


async def drained(jobs):
    await asyncio.gather(*jobs.tasks)


def test_grid_atomic_durable_dispatch_and_idempotent_selective_retry(store):
    async def scenario():
        driver = Driver()
        jobs = Jobs(store, driver)
        grids = GridExperiments(jobs)
        preview = await grids.preview(grid_request())
        assert preview["ready"] and preview["job_count"] == 4
        assert [store.get("previews", row["preview_id"])["effective"]["seeds"]["1.seed"] for row in preview["cells"]] == [7, 8, 9, 10]
        request = {"preview_id": preview["id"], "idempotency_key": "grid-once"}
        accepted = grids.submit(request)
        assert len(store.all("jobs")) == 4
        assert not any(method == "POST" for method, _, _ in driver.calls)
        await drained(jobs)
        repeated = grids.submit(request)
        assert repeated["id"] == accepted["id"] and repeated["state"] == "queued"
        assert sum(path == "/prompt" for _, path, _ in driver.calls) == 4
        first = repeated["cells"][0]["job_id"]
        store.update("jobs", first, {"state": "failed"})
        frozen = store.get("jobs", first)["submission"]
        retry_request = {"indices": [0], "confirmed": True, "idempotency_key": "retry-once"}
        retry = grids.retry(accepted["id"], retry_request)
        await drained(jobs)
        assert len(store.all("jobs")) == 5
        assert store.get("jobs", retry["cells"][0]["job_id"])["submission"] == frozen
        grids.retry(accepted["id"], retry_request)
        assert len(store.all("jobs")) == 5
        with pytest.raises(StudioError, match="failed, cancelled or lost"):
            grids.retry(accepted["id"], {"indices": [1], "confirmed": True, "idempotency_key": "retry-running"})
    asyncio.run(scenario())


def test_grid_invalid_cells_are_visible_and_block_until_explicitly_excluded(store):
    async def scenario():
        grids = GridExperiments(Jobs(store, Driver()))
        request = grid_request()
        request["axes"] = [{"name": "root:1:steps", "values": [2, 999]}]
        preview = await grids.preview(request)
        assert not preview["ready"] and len(preview["cells"]) == 2
        assert preview["cells"][1]["errors"]
        with pytest.raises(StudioError, match="fully validated"):
            grids.submit({"preview_id": preview["id"], "idempotency_key": "invalid"})
        assert not store.all("jobs")
        request["excluded"] = [1]
        corrected = await grids.preview(request)
        assert corrected["ready"] and corrected["job_count"] == 1
        assert corrected["cells"][1]["errors"]
    asyncio.run(scenario())


def test_grid_limits_unknown_outcomes_and_transaction_rollback(store):
    async def scenario():
        jobs = Jobs(store, Driver())
        grids = GridExperiments(jobs)
        request = grid_request()
        request["axes"] = [{"name": "root:1:text", "values": ["x"] * 1025}]
        with pytest.raises(StudioError, match="1024"):
            await grids.preview(request)
        preview = await grids.preview(grid_request())
        accepted = grids.submit({"preview_id": preview["id"], "idempotency_key": "grid-crash"})
        for task in jobs.tasks:
            task.cancel()
        await asyncio.gather(*jobs.tasks, return_exceptions=True)
        restored = Store(store.directory)
        try:
            restored.recover()
            state = GridExperiments(Jobs(restored, Driver())).get(accepted["id"])
            assert state["state"] == "unknown"
            with pytest.raises(StudioError, match="failed, cancelled or lost"):
                grids.retry(accepted["id"], {"indices": [0], "confirmed": True, "idempotency_key": "unknown-retry"})
        finally:
            restored.close()
    asyncio.run(scenario())
    with pytest.raises(StudioError, match="finite JSON"):
        store.reserve_group("grid_runs", "rollback", {}, {"id": "bad-grid"},
                            [{"id": "bad-child", "state": "submitting", "bad": float("nan")}])
    assert store.request("grid_runs", "rollback", {}) is None
    with pytest.raises(StudioError, match="not found"):
        store.get("grid_runs", "bad-grid")


def saved_job(store, identity="job", prompt_id="prompt"):
    return store.create("jobs", {"id": identity, "state": "queued", "prompt_id": prompt_id,
                                 "submission": {"prompt": {}, "workflow": {}, "digest": "d"}})


def test_events_require_identity_are_durable_ordered_and_terminal_monotonic(store):
    saved_job(store)
    jobs = Jobs(store, Driver())
    jobs.consume_event({"type": "progress", "data": {"value": 1, "max": 10}})
    jobs.consume_event({"type": "progress", "data": {"prompt_id": "elsewhere", "value": 1, "max": 10}})
    assert store.get("jobs", "job")["state"] == "queued"
    # ComfyUI gives a time to the messages it keeps in the history, never to progress.
    event = {"type": "execution_cached", "data": {"prompt_id": "prompt", "nodes": ["1"], "timestamp": 20}}
    jobs.consume_event(event)
    watermark = store.events()["latest_cursor"]
    jobs.consume_event(event)
    assert store.events()["latest_cursor"] == watermark, "the same message, read again from the history"
    jobs.consume_event({"type": "execution_start", "data": {"prompt_id": "prompt", "timestamp": 10}})
    assert store.get("jobs", "job")["phase"] == "execution_cached", "a late message changes nothing"
    jobs.consume_event({"type": "execution_success", "data": {"prompt_id": "prompt", "timestamp": 30}})
    jobs.consume_event({"type": "execution_start", "data": {"prompt_id": "prompt", "timestamp": 40}})
    restored = Store(store.directory)
    try:
        assert restored.get("jobs", "job")["state"] == "succeeded"
        assert restored.get("jobs", "job")["phase"] == "execution_success"
        assert len(restored.get("jobs", "job")["backend_events"]) == 4
        assert restored.client_id == store.client_id
    finally:
        restored.close()


def test_a_second_pass_with_equal_numbers_is_shown_like_the_first(store):
    """ComfyUI samples once per latent of a list or tile, and starts a lazy node twice; none of it carries a time."""
    saved_job(store)
    jobs = Jobs(store, Driver())

    def shown(kind, **data):
        jobs.consume_event({"type": kind, "data": {"prompt_id": "prompt", **data}}, live=True)
        job = store.get("jobs", "job")
        return job["current_node"], (job["progress"] or {}).get("value"), (job.get("node_progress") or {}).get("3")

    shown("executing", node="3", display_node="3")
    for _pass in range(2):
        for step in (1, 2, 3):
            nodes = {"3": {"value": step, "max": 3, "state": "running", "node_id": "3", "prompt_id": "prompt"}}
            shown("progress_state", nodes=nodes)
            assert shown("progress", value=step, max=3, node="3") == ("3", step, nodes["3"])
    shown("executing", node="7")
    shown("executing", node="8")
    shown("progress", value=3, max=3, node="8")
    assert shown("executing", node="7")[:2] == ("7", None)


@pytest.mark.parametrize("live", [False, True])
def test_a_node_that_starts_clears_the_step_count_of_the_node_before_it(store, live):
    """The viewer and Queue show the stored steps, so they must belong to the node that runs.

    ComfyUI reports steps for samplers only. Without the clear, a VAE decode that
    follows a sampler would show the sampler's last count as if it were its own.
    """
    saved_job(store)
    jobs = Jobs(store, Driver())

    def observe(kind, **data):
        jobs.consume_event({"type": kind, "data": {"prompt_id": "prompt", **data}}, live=live)
        row = page_jobs(store, {"job_id": "job"})["items"][0]
        assert row["progress"] == store.get("jobs", "job").get("progress"), "the summary carries the stored steps"
        return row

    observe("execution_start", timestamp=10)
    assert observe("executing", node="3")["progress"] is None
    assert observe("progress", node="3", value=20, max=20)["progress"] == {"value": 20, "max": 20, "node": "3"}
    started = observe("executing", node="5")
    assert started["progress"] is None and started["state"] == "running"
    assert store.get("jobs", "job")["current_node"] == "5"
    assert observe("progress", node="5", value=2, max=8)["progress"] == {"value": 2, "max": 8, "node": "5"}
    assert observe("execution_success", timestamp=30)["progress"] is None
    assert observe("executing", node=None)["progress"] is None
    # A live success waits for history settlement before the job reads succeeded.
    assert store.get("jobs", "job")["state"] == ("running" if live else "succeeded")


def test_history_beyond_recent_page_reconciles_outputs_and_cancellation_receipts(store):
    saved_job(store)

    class ScopedDriver(Driver):
        async def history_prompt(self, identity):
            return {identity: {"status": {"completed": True}, "outputs": {"9": {"images": [{"filename": "ok.png"}]}}}}

        async def cancel_prompt(self, identity):
            self.calls.append(("CANCEL", identity, None))
            return {"cancelled": True}

    async def scenario():
        driver = ScopedDriver()
        jobs = Jobs(store, driver)
        driver.queue["queue_running"] = [[0, "prompt", {}, {}]]
        result = await jobs.cancel("job", {"confirmed": True})
        assert result["state"] == "cancel_requested"
        assert result["cancellation"]["receipt"] == {"cancelled": True}
        assert not any(path == "/interrupt" for _, path, _ in driver.calls)
        driver.queue["queue_running"] = []
        await jobs.reconcile()
        assert store.get("jobs", "job")["state"] == "succeeded"
        assert len(store.all("artifacts")) == 1  # Cancellation never erases completed outputs.
    asyncio.run(scenario())


def test_history_keyset_filtering_retains_all_pages_and_literal_search(store):
    for index in range(240):
        store.create("artifacts", {"id": str(index), "created_at": index, "kind": "image", "operation": "image",
                                   "status": "succeeded", "project_id": "project", "search_text": "cat%_" if index % 2 else "catalogue",
                                   "model_ids": ["model-a"], "metadata": {"width": 512}})
    query = {"limit": 17, "q": "cat%_", "model": "model-a", "width": "512", "project_id": "project"}
    identities = []
    while True:
        page = page_artifacts(store, query)
        identities.extend(row["id"] for row in page["items"])
        if page["next_cursor"] is None:
            break
        query["cursor"] = page["next_cursor"]
    assert len(identities) == len(set(identities)) == 120
    assert not page_artifacts(store, {"q": "' OR 1=1 --"})["items"]
    cursor = page_artifacts(store, {"limit": 1})["next_cursor"]
    with pytest.raises(StudioError, match="changed filters"):
        page_artifacts(store, {"cursor": cursor, "q": "changed"})
    saved_job(store)
    assert page_jobs(store, {"status": "queued"})["items"][0]["id"] == "job"


@pytest.mark.parametrize("typed", [
    "\u043c\u0430\u044f\u043a", "\u706f\u5854", "caf\u00e9", "\U0001f5fc", 'a "quoted" sign', "\\(style\\)", "at dusk",
])
def test_job_search_and_the_model_filters_find_text_as_it_is_typed(store, typed):
    prompt = ('\u043c\u0430\u044f\u043a \u706f\u5854 caf\u00e9 \U0001f5fc a "quoted" sign it\'s \\(style\\) at dusk')
    models = [{"node_id": "1", "input": "unet_name", "name": typed + ".safetensors"}]
    submission = {"effective": {"values": {"root:1:text": prompt}}, "requested": {}, "model_identities": models}
    store.create("jobs", {"id": "match", "state": "queued", "created_at": 1, "submission": submission})
    store.create("jobs", {"id": "other", "state": "queued", "created_at": 2, "submission": {
        "effective": {"values": {"root:1:text": "a plain sign"}}, "requested": {}, "model_identities": []}})
    import_artifacts(store, "match", {"9": {"images": [{"filename": "a.png"}]}})
    import_artifacts(store, "other", {"9": {"images": [{"filename": "b.png"}]}})
    for query in ({"q": typed}, {"model": typed}, {"q": typed, "model": typed}):
        assert [row["id"] for row in page_jobs(store, query)["items"]] == ["match"], query
        assert [row["job_id"] for row in page_artifacts(store, query)["items"]] == ["match"], query


def test_live_previews_require_prompt_metadata_and_do_not_become_final_outputs(store, monkeypatch):
    import dgx_monarch.studio.live_preview as preview
    monkeypatch.setattr(preview, "FRAME_COUNT", 1)
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")
    metadata = json.dumps({"prompt_id": "prompt", "node_id": "1", "image_type": "image/png"}).encode()
    frame = struct.pack(">II", 4, len(metadata)) + metadata + image.getvalue()
    assert parse_frame(struct.pack(">II", 1, len(metadata)) + metadata + image.getvalue()) is None
    message = parse_frame(frame)
    accept_preview(store, message)
    assert not store.all("artifacts")
    saved_job(store)
    accept_preview(store, message)
    artifact = store.all("artifacts")[0]
    data, mime = preview_frame(store, artifact["id"])
    assert mime == "image/jpeg" and data.startswith(b"\xff\xd8")
    assert artifact["intermediate"] and artifact["provenance"]["status"] == "approximate_live_preview"
    saved_job(store, "job-two", "prompt-two")
    message["data"]["prompt_id"] = "prompt-two"
    accept_preview(store, message)
    with pytest.raises(StudioError, match="bounded cache"):
        preview_frame(store, artifact["id"])


def test_runtime_capture_does_not_claim_global_telemetry_as_job_execution(store):
    async def scenario():
        jobs = Jobs(store, Driver())
        value = await jobs.preview(draft())
        assert value["versions"]["driver"] == "test-version"
        assert "argv" not in value["runtime_observation"]["reported"]
        assert value["effective_topology"] == "pending_backend_admission"
        assert value["model_fingerprints"] == "unavailable"
    asyncio.run(scenario())


def test_style_grid_freezes_ordered_saved_revisions_through_dispatch_and_retry(store):
    async def scenario():
        store.save_record("styles", "paint", {"prompt": "painting of {prompt}"}, 0)
        store.save_record("styles", "frame", {"prompt": "framed {prompt}"}, 0)
        jobs = Jobs(store, Driver())
        grids = GridExperiments(jobs)
        request = grid_request()
        request["draft"].update(style_bindings={"prompt": "root:1:text"}, styles=[{"id": "old", "prompt": "old"}])
        request["axes"] = [{"name": "styles", "values": [[], ["paint", "frame"], ["frame", "paint"]]},
                           {"name": "root:1:steps", "values": [2, 4]}]
        preview = await grids.preview(request)
        assert preview["ready"] and preview["job_count"] == 6
        texts = [store.get("previews", row["preview_id"])["prompt"]["1"]["inputs"]["text"] for row in preview["cells"]]
        assert texts == ["cat", "cat", "framed painting of cat", "framed painting of cat", "painting of framed cat", "painting of framed cat"]
        assert [row["id"] for row in preview["cells"][2]["style_records"]] == ["paint", "frame"]
        store.save_record("styles", "paint", {"prompt": "changed {prompt}"}, 1)
        submit = {"preview_id": preview["id"], "idempotency_key": "style-grid"}
        result = grids.submit(submit)
        await drained(jobs)
        assert grids.submit(submit)["id"] == result["id"]
        first = result["cells"][2]["job_id"]
        frozen = store.get("jobs", first)["submission"]
        assert frozen["prompt"]["1"]["inputs"]["text"] == "framed painting of cat"
        assert frozen["requested"]["style_records"][0]["revision"] == 1
        store.update("jobs", first, {"state": "failed"})
        retry_request = {"indices": [2], "confirmed": True, "idempotency_key": "style-retry"}
        retried = grids.retry(result["id"], retry_request)
        await drained(jobs)
        assert store.get("jobs", retried["cells"][2]["job_id"])["submission"] == frozen
        grids.retry(result["id"], retry_request)
        assert len(store.all("jobs")) == 7
    asyncio.run(scenario())


def test_style_grid_missing_records_are_visible_and_explicitly_excludable(store):
    async def scenario():
        request = grid_request()
        request["draft"]["style_bindings"] = {"prompt": "root:1:text"}
        request["axes"] = [{"name": "styles", "values": [[], ["missing"], "malformed"]}]
        grids = GridExperiments(Jobs(store, Driver()))
        preview = await grids.preview(request)
        assert not preview["ready"]
        assert not preview["cells"][0]["errors"]
        assert all(row["errors"] for row in preview["cells"][1:])
        request["excluded"] = [1, 2]
        preview = await grids.preview(request)
        assert preview["ready"] and preview["job_count"] == 1
    asyncio.run(scenario())


def test_fixed_grid_preserves_draft_seeds_despite_stale_increment_controls(store):
    async def scenario():
        request = grid_request()
        request.update(seed_policy="fixed", base_seed=42, seed_binding="root:1:seed")
        grids = GridExperiments(Jobs(store, Driver()))
        preview = await grids.preview(request)
        assert preview["ready"]
        assert all(store.get("previews", row["preview_id"])["prompt"]["1"]["inputs"]["seed"] == 5
                   for row in preview["cells"])
        request["draft"]["values"] = {"root:1:seed": 8}
        request.update(seed_binding="deleted:node:seed", base_seed=-1)
        preview = await grids.preview(request)
        assert all(store.get("previews", row["preview_id"])["prompt"]["1"]["inputs"]["seed"] == 8
                   for row in preview["cells"])
    asyncio.run(scenario())


def test_experiment_record_freezes_grid_definition_and_live_outcome_without_dispatch(store):
    from dgx_monarch.studio.experiment_records import bind_grid_record

    async def scenario():
        jobs = Jobs(store, Driver())
        grids = GridExperiments(jobs)
        preview = await grids.preview(grid_request())
        grid = grids.submit({"preview_id": preview["id"], "idempotency_key": "linked-grid"})
        await drained(jobs)
        failed = grid["cells"][0]["job_id"]
        store.update("jobs", failed, {"state": "failed"})
        calls = len(jobs.client.calls)
        source = {"name": "Linked experiment", "grid_id": grid["id"], "extension": {"retained": True}}
        linked = bind_grid_record(store, source)
        assert linked["grid_request"] == grid_request()
        assert linked["grid_snapshot"]["cells"][0]["state"] == "failed"
        assert linked["grid_source"]["state"] == "available"
        assert source == {"name": "Linked experiment", "grid_id": grid["id"], "extension": {"retained": True}}
        assert len(jobs.client.calls) == calls and len(store.all("jobs")) == 4
        linked["grid_id"] = "unavailable-imported-grid"
        restored = bind_grid_record(store, linked)
        assert restored["grid_request"] == grid_request()
        assert restored["grid_source"]["state"] == "unavailable"
        assert len(jobs.client.calls) == calls and len(store.all("jobs")) == 4
    asyncio.run(scenario())


@pytest.mark.parametrize("data", [{"timestamp": 10**400}, {"timestamp": float("nan")},
                                  {"nodes": "deep"}, {"value": float("inf"), "max": 10}])
def test_unboundable_driver_events_are_ignored_without_raising(store, data):
    from dgx_monarch.studio.job_observations import observation

    if data.get("nodes") == "deep":
        nested: dict = {}
        for _ in range(5000):
            nested = {"n": nested}
        data = {"nodes": nested}
    message = {"type": "progress_state" if "nodes" in data else "progress", "data": {"prompt_id": "prompt", **data}}
    assert observation(message) is None
    saved_job(store)
    Jobs(store, Driver()).consume_event(message)
    assert store.get("jobs", "job")["state"] == "queued"


def test_telemetry_freshness_survives_a_backward_wall_clock_step(store):
    import time

    async def scenario():
        jobs = Jobs(store, Driver())
        # The wall clock stepped back an hour after this sample was observed long ago.
        jobs.telemetry = {"state": "connected", "observed_at": time.time() + 3600,
                          "sample": {"diagnostic_identity": {"stale": True}, "comfy": {}}}
        jobs.telemetry_clock = time.monotonic() - 120
        assert "monarch_diagnostic_identity" not in await jobs.capture_runtime()
        jobs.telemetry_clock = time.monotonic()
        runtime = await jobs.capture_runtime()
        assert runtime["monarch_diagnostic_identity"] == {"stale": True}
    asyncio.run(scenario())
