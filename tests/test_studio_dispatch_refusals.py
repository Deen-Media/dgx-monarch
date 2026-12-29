"""POST /prompt outcomes: a definite refusal fails, a partial acceptance warns, anything else stays unknown."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from dgx_monarch.studio.comfy import DRIVER_NOT_RUNNING, node_error_rows, rejection
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.grid_views import live_view, read
from dgx_monarch.studio.history import page_jobs
from dgx_monarch.studio.jobs import Jobs
from dgx_monarch.studio.store import Store
from dgx_monarch.studio.submission_guard import node_error_summary
from dgx_monarch.studio.wire_records import snapshot_window

NODE_ERRORS = {"7": {"class_type": "KSampler", "dependent_outputs": ["9"], "errors": [{
    "type": "value_not_in_list", "message": "Value not in list: /home/user/private.safetensors",
    "details": "ckpt_name: 'private.safetensors' not in [...]", "extra_info": {"input_name": "ckpt_name",
                                                                            "received_value": "private.safetensors"}}]}}


def refusal(status, detail=None, omitted=0):
    exc = StudioError("driver_rejected", f"Driver returned HTTP {status}; inspect its local diagnostics.", 502)
    if status is not None:
        exc.upstream_status = status  # as the driver transport raises it
        exc.upstream_detail, exc.upstream_omitted = detail, omitted
    return exc


class Driver:
    def __init__(self, answer):
        self.answer, self.posts = answer, []

    async def request(self, method, path, data=None):
        if method == "POST" and path == "/prompt":
            self.posts.append(data)
            if isinstance(self.answer, BaseException):
                raise self.answer
            return self.answer(data) if callable(self.answer) else self.answer
        return {"queue_running": [], "queue_pending": []} if path == "/queue" else {}


class Lookups(Driver):
    """A driver whose history can be asked for one prompt, and holds none."""

    def __init__(self, answer):
        super().__init__(answer)
        self.lookups = []

    async def history_prompt(self, identity):
        self.lookups.append(identity)
        return {}


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "state")
    yield value
    value.close()


def submitted(store):
    job, _ = store.reserve("jobs", "key", {"preview_id": "p"}, {
        "id": "job", "state": "submitting", "prompt_id": None, "client_prompt_id": str(uuid.uuid4()),
        "submission": {"prompt": {"1": {"class_type": "KSampler", "inputs": {}}}, "workflow": {}, "digest": "d"}})
    return job


@pytest.mark.parametrize("status", [400, 404, 413, 499])
def test_client_error_from_prompt_is_a_definite_failure_with_clean_node_errors(store, status):
    job = submitted(store)
    rows = [{"node_id": "7", "class_type": "KSampler", "input_name": "ckpt_name", "type": "value_not_in_list"}]
    driver = Lookups(refusal(status, rows))
    jobs = Jobs(store, driver)
    asyncio.run(jobs.dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "failed"
    assert value["error"]["code"] == "prompt_rejected" and value["error"]["status"] == status
    assert value["error"]["node_errors"] == rows
    # A failed job can be retried; an unknown one could not.
    assert value["prompt_id"] is None
    # The refusal settles the job: it never enters the lookup rotation or reads as absent.
    asyncio.run(jobs.reconcile())
    assert driver.lookups == [] and "absence" not in store.get("jobs", "job")


@pytest.mark.parametrize("failure", [refusal(500), refusal(502), refusal(None),
                                     StudioError("driver_unknown", "lost", 503)])
def test_server_and_transport_failures_stay_unknown(store, failure):
    job = submitted(store)
    asyncio.run(Jobs(store, Driver(failure)).dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "unknown" and value["error"]["code"] == failure.code


def test_a_prompt_that_found_no_driver_was_not_sent_and_can_be_retried(store, monkeypatch):
    """A crash of ComfyUI in the middle of a grid left every later cell unknown, and unknown is never retried."""
    job = submitted(store)
    driver = Lookups(StudioError("driver_not_running", DRIVER_NOT_RUNNING, 503))
    jobs = Jobs(store, driver)
    asyncio.run(jobs.dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "failed" and value["error"]["code"] == "driver_not_running"
    assert "never sent" in value["error"]["message"] and value["prompt_id"] is None
    # The restarted driver does not hold it, and that says nothing new: the job stays settled.
    driver.answer = None
    asyncio.run(jobs.reconcile())
    settled = store.get("jobs", "job")
    assert driver.lookups == [] and settled["state"] == "failed" and "absence" not in settled
    monkeypatch.setattr(jobs, "revalidate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(jobs, "launch", lambda coroutine: coroutine.close())
    assert jobs.retry("job", {"confirmed": True, "idempotency_key": "again"})["retry_of"] == "job"


def test_accepted_prompt_with_node_errors_is_queued_with_a_cleaned_warning(store):
    job = submitted(store)
    driver = Driver(lambda data: {"prompt_id": data["prompt_id"], "number": 3, "node_errors": NODE_ERRORS})
    asyncio.run(Jobs(store, driver).dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "queued" and value["prompt_id"] == job["client_prompt_id"]
    warning = value["driver_warnings"][0]
    assert warning["code"] == "node_errors"
    assert warning["node_errors"] == [{"node_id": "7", "class_type": "KSampler", "input_name": "ckpt_name",
                                       "type": "value_not_in_list"}]
    assert "private" not in str(value["driver_warnings"])


def rows_shown(store):
    """The job as the snapshot, the history and one job's own page of it give it."""
    return [snapshot_window(store)[0]["jobs"][0], page_jobs(store, {})["items"][0], page_jobs(store, {"job_id": "job"})["items"][0]]


def test_a_job_queued_without_an_output_says_so_in_every_list_while_it_runs_and_after(store):
    job = submitted(store)
    driver = Driver(lambda data: {"prompt_id": data["prompt_id"], "number": 3, "node_errors": NODE_ERRORS})
    asyncio.run(Jobs(store, driver).dispatch(job))
    warnings = store.get("jobs", "job")["driver_warnings"]
    for state in ("queued", "running", "succeeded"):
        store.update("jobs", "job", {"state": state})
        assert [row["driver_warnings"] for row in rows_shown(store)] == [warnings] * 3
        assert "node_errors_omitted" not in warnings[0]


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("faults", [20, 100])
def test_a_list_names_the_first_refused_inputs_and_counts_the_others(store, accepted, faults):
    """Above 64 the record does not hold the rest either, and still says how many there were."""
    job = submitted(store)
    many = {str(index): NODE_ERRORS["7"] for index in range(faults)}
    kept = min(faults, 64)
    refused = refusal(400, [{"node_id": str(index), "class_type": "KSampler", "input_name": "ckpt_name",
                             "type": "value_not_in_list"} for index in range(kept)], omitted=faults - kept)
    asyncio.run(Jobs(store, Driver(
        (lambda data: {"prompt_id": data["prompt_id"], "node_errors": many}) if accepted else refused)).dispatch(job))

    def holder(record):
        return record["driver_warnings"][0] if accepted else record["error"]

    full = holder(store.get("jobs", "job"))
    assert len(full["node_errors"]) == kept and full.get("node_errors_omitted") == (faults - kept or None)
    for row in rows_shown(store):
        assert holder(row) == {**full, "node_errors": full["node_errors"][:8], "node_errors_omitted": faults - 8}
        assert (row["driver_warnings"] is None) is not accepted


@pytest.mark.parametrize("accepted", [True, False])
def test_a_check_that_raised_is_stored_with_the_reason_comfyui_gives(store, accepted):
    """Its code says only that the check failed; a typed value or a path in any other fault's words stays behind."""
    job = submitted(store)
    raised = {"type": "exception_during_inner_validation", "message": "Exception when validating inner node", "details": "d",
              "extra_info": {"input_name": "images", "exception_message": "the list is empty", "traceback": ["private"]}}
    faults = {"3": {"class_type": "LoadImage", "errors": [raised, *NODE_ERRORS["7"]["errors"]]}}
    rows, omitted = node_error_rows({"node_errors": faults})
    asyncio.run(Jobs(store, Driver((lambda data: {"prompt_id": data["prompt_id"], "node_errors": faults}) if accepted
                                   else refusal(400, rows, omitted))).dispatch(job))
    record = store.get("jobs", "job")
    holder = record["driver_warnings"][0] if accepted else record["error"]
    assert holder["node_errors"] == rows == [
        {"node_id": "3", "class_type": "LoadImage", "input_name": "images", "type": "exception_during_inner_validation",
         "reason": "the list is empty"},
        {"node_id": "3", "class_type": "LoadImage", "input_name": "ckpt_name", "type": "value_not_in_list"}]
    assert [(row["driver_warnings"][0] if accepted else row["error"])["node_errors"] for row in rows_shown(store)] == [rows] * 3


@pytest.mark.parametrize("code", [["exception_during_validation"], {"a": 1}, None, 3])
def test_a_refusal_whose_fault_has_no_text_as_its_type_is_still_a_failure(store, code):
    """It settled as unknown, which cannot be retried, though the driver had refused the prompt."""
    faults = {"3": {"class_type": "LoadImage", "errors": [{"type": code, "details": "d", "extra_info": {"input_name": "image"}}]}}
    refused = rejection("/prompt", 400, json.dumps({"node_errors": faults}).encode())
    asyncio.run(Jobs(store, Driver(refused)).dispatch(submitted(store)))
    job = store.get("jobs", "job")
    assert job["state"] == "failed"
    kept = [{"node_id": "3", "class_type": "LoadImage", "input_name": "image", "type": "3" if code == 3 else None}]
    assert job["error"]["node_errors"] == kept == node_error_summary(faults)["node_errors"]


def test_a_grid_cell_whose_job_lost_an_output_says_so_beside_its_state(store):
    """Each cell of this run reads succeeded, and one of them wrote only a part of its files."""
    many = {str(index): NODE_ERRORS["7"] for index in range(70)}
    for name in ("first-try", "whole", "part"):
        store.create("jobs", {"id": name, "state": "submitting", "prompt_id": None, "client_prompt_id": str(uuid.uuid4()),
                              "submission": {"prompt": {}, "workflow": {}, "digest": "d"}})
    for name, errors in (("first-try", many), ("whole", {}), ("part", many)):
        asyncio.run(Jobs(store, Driver(lambda data, errors=errors: {"prompt_id": data["prompt_id"], "node_errors": errors}))
                    .dispatch(store.get("jobs", name)))
        store.update("jobs", name, {"state": "succeeded"})
    stored = store.get("jobs", "part")["driver_warnings"][0]
    cells = [{"index": 0, "job_id": "whole", "attempts": ["first-try", "whole"], "driver_warnings": ["an earlier attempt's"]},
             {"index": 1, "job_id": "part", "attempts": ["part"]}, {"index": 2, "excluded": True}]
    store.create("grid_runs", {"id": "grid", "cells": cells, "total": 3})
    for compact in (True, False):
        view = live_view(store, read(store, "grid_runs", "grid", compact=compact))
        whole, part, excluded = view["cells"]
        assert view["state"] == whole["state"] == part["state"] == "succeeded"
        assert whole["driver_warnings"] is None and not excluded.get("driver_warnings")
        assert part["driver_warnings"] == [{**stored, "node_errors": stored["node_errors"][:1], "node_errors_omitted": 69}]


def test_accepted_prompt_without_node_errors_carries_no_warning(store):
    job = submitted(store)
    asyncio.run(Jobs(store, Driver(lambda data: {"prompt_id": data["prompt_id"], "node_errors": {}})).dispatch(job))
    assert "driver_warnings" not in store.get("jobs", "job")


@pytest.mark.parametrize("answer", [[], {"prompt_id": None}, {"prompt_id": "../x"}, "accepted"])
def test_malformed_acknowledgement_stays_unknown_and_keeps_its_companion_identity(store, answer):
    job = submitted(store)
    driver = Driver(answer)
    asyncio.run(Jobs(store, driver).dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "unknown" and value["error"]["code"] == "submission_unknown"
    assert value["client_prompt_id"] == job["client_prompt_id"]
    assert driver.posts[0]["prompt_id"] == job["client_prompt_id"]


def test_node_error_summary_is_bounded_and_drops_values():
    many = {str(index): {"class_type": "X" * 500, "errors": [{"type": "t\x00ype", "message": "secret",
                                                              "extra_info": {"input_name": "in", "received_value": "v"}}]}
            for index in range(100)}
    summary = node_error_summary(many)
    rows = summary["node_errors"]
    assert len(rows) == 64 and summary["node_errors_omitted"] == 36
    assert rows[0] == {"node_id": "0", "class_type": "X" * 128, "input_name": "in", "type": "type"}
    assert "secret" not in str(rows) and "received_value" not in str(rows)
    assert node_error_summary([{"node_id": 7, "class_type": "A", "input_name": None, "type": "t", "extra": "x"}]) == {
        "node_errors": [{"node_id": "7", "class_type": "A", "input_name": None, "type": "t"}]}
    assert node_error_summary(None) == node_error_summary({"1": "bad"}) == {"node_errors": []}


def test_unexpected_dispatch_fault_settles_unknown_and_reports_the_driver_state(store, monkeypatch):
    job = submitted(store)
    jobs = Jobs(store, Driver(lambda data: {"prompt_id": data["prompt_id"]}))

    async def broken():
        raise RuntimeError("synthetic fault")
    monkeypatch.setattr(jobs.runtime_events, "poll", broken)
    asyncio.run(jobs.dispatch(job))
    value = store.get("jobs", "job")
    assert value["state"] == "unknown" and value["error"]["code"] == "studio_internal"
    assert jobs.driver["state"] == "unavailable" and jobs.driver["code"] == "studio_internal"
