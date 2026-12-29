"""A render's record says when the driver first heard from its ComfyUI request.

dgxm top reads it (tui/run_story.py, tests/test_tui_run_story.py) to leave out the
stages of an earlier request. Here the driver's side: which time each record carries.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from dgx_monarch import driver_spend_marks, first_render, telemetry, telemetry_request
from real_comfy_helpers import real_comfy


@pytest.fixture
def driver(monkeypatch):
    """The render record on a fake clock, with the prompt ComfyUI runs named by the test."""
    state = SimpleNamespace(now=100.0, prompt=None, progress=telemetry.RenderProgress())
    clock = SimpleNamespace(time=lambda: state.now, monotonic=lambda: state.now)
    monkeypatch.setattr(telemetry, "time", clock)
    monkeypatch.setattr(telemetry_request, "time", clock)
    monkeypatch.setattr(telemetry_request, "_SINCE", {})
    monkeypatch.setattr(telemetry, "render_progress", state.progress)
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", SimpleNamespace(
        get_executing_context=lambda: state.prompt and SimpleNamespace(prompt_id=state.prompt)))
    first_render.reset()
    yield state
    first_render.reset()


def _start(driver, prompt: str | None, at: float) -> object:
    driver.prompt, driver.now = prompt, at
    return driver.progress.start(8, {"model": "m"}, token=object())


def test_a_render_says_when_its_request_was_first_heard_from(driver):
    driver.prompt = "first"
    first_render.load_deferred("load_model")  # cancelled before its render
    token = _start(driver, "second", 160.0)
    assert driver.progress.snapshot()["request_since"] == 160.0
    driver.now = 200.0
    driver.progress.finish(token)
    assert driver.progress.snapshot()["last"]["request_since"] == 160.0

    driver.prompt, driver.now = "third", 210.0
    first_render.load_deferred("load_uncond_model")
    token = _start(driver, "third", 230.0)
    assert driver.progress.snapshot()["request_since"] == 210.0
    driver.progress.finish(token)
    _start(driver, "third", 240.0)  # a second sampler node of that request
    assert driver.progress.snapshot()["request_since"] == 210.0


def test_a_prompt_id_that_comes_twice_starts_a_new_time(driver, monkeypatch):
    """ComfyUI keeps a client's own prompt id, so a cancelled request between the two queues
    of one id left its stages in the run of the second."""
    queue = SimpleNamespace(currently_running={}, task_counter=0, mutex=None)
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(
        PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=queue))))

    def run(prompt: str, at: float) -> float:
        queue.currently_running = {queue.task_counter: (0, prompt, {}, {}, [])}
        queue.task_counter += 1
        driver.progress.finish(_start(driver, prompt, at))
        return driver.progress.snapshot()["last"]["request_since"]

    assert run("client's own", 100.0) == 100.0
    driver.prompt, driver.now = "client's own", 105.0
    assert telemetry_request.since() == 100.0  # the same run, a later sampler
    assert run("another, cancelled", 110.0) == 110.0
    assert run("client's own", 120.0) == 120.0


def test_the_time_is_never_later_than_the_requests_first_notice(monkeypatch):
    monkeypatch.setattr(telemetry_request, "_SINCE", {})
    monkeypatch.setattr(telemetry_request, "raising_prompt_id", lambda: "real clock")
    first_render.reset()
    first_render.load_deferred("load_model")
    first_render.reset()
    assert telemetry_request.since() <= telemetry.events_tail(1)[0]["t"]


def test_overlapping_renders_keep_the_oldest_ones_request(driver):
    first = _start(driver, "first", 100.0)
    second = _start(driver, "second", 110.0)
    assert driver.progress.snapshot()["started"] == driver.progress.snapshot()["request_since"] == 100.0
    driver.progress.finish(first)
    driver.progress.finish(second)
    last = driver.progress.snapshot()["last"]
    assert last["started_at"] == last["request_since"] == 100.0


def test_a_render_outside_a_request_sends_no_time_and_no_older_one(driver):
    driver.progress.finish(_start(driver, "first", 100.0))
    driver.progress.finish(_start(driver, None, 110.0))
    assert driver.progress.snapshot()["last"]["request_since"] is None


def test_the_prompt_id_stays_on_the_driver(driver):
    first_render.nccl_deferred()
    driver.progress.finish(_start(driver, "prompt-not-to-publish", 100.0))
    first_render.load_deferred("load_model")
    sent = json.dumps([driver.progress.snapshot(), telemetry.events_tail(256)])
    assert '"request_since": 100.0' in sent and "prompt-not-to-publish" not in sent


def test_the_times_kept_are_bounded(driver):
    for index in range(driver_spend_marks._LIMIT + 5):
        driver.prompt = f"prompt {index}"
        assert telemetry_request.since() == driver.now
    assert len(telemetry_request._SINCE) == driver_spend_marks._LIMIT


def test_comfyui_names_the_request_around_a_running_node(monkeypatch):
    monkeypatch.setattr(telemetry_request, "_SINCE", {})
    with real_comfy("request-time", "comfy_execution.utils") as (_ops, utils):
        with utils.CurrentNodeContext("first", "1", 0):
            first = telemetry_request.since()
        with utils.CurrentNodeContext("second", "7", None):
            second = telemetry_request.since()
            assert telemetry_request.since() == second
        with utils.CurrentNodeContext("first", "2", 0):
            assert telemetry_request.since() == first
        assert set(telemetry_request._SINCE) == {"first", "second"}
        assert telemetry_request.since() is None
