"""A finished render keeps its summary, and the gate chip keeps its scope.

The tracker retains the last finished render's model, steps, wall time and end
stamp, and its ceremony flag tells a cold first render from a warm one. A
render that was cancelled, failed or refused leaves that summary alone.

Pure telemetry: no ComfyUI, no route, no browser.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import comfy_interrupt_helpers
import dgx_monarch.nodes.common as common
from dgx_monarch import first_render, mesh_setup, telemetry
from dgx_monarch.nodes.pending import PendingRender, PendingRenderHandoff
from dgx_monarch.telemetry import RenderProgress
from render_sessions_helpers import _real_handle, _stub_direct_submit

REPO = Path(__file__).parents[1]
PANEL = REPO / "web" / "js" / "dgx_monarch_panel.js"
TIMELINE = REPO / "web" / "js" / "dgx_monarch_timeline.js"
TIMELINE_MODEL = REPO / "web" / "js" / "dgx_monarch_timeline_model.js"


def _run(progress: RenderProgress, model: str, steps: int) -> None:
    token = progress.start(steps, {"model": model}, token=object())
    for step in range(1, steps + 1):
        progress.step(step, steps)
    progress.finish(token)


def test_a_finished_render_retains_model_steps_wall_and_end_stamp():
    progress = RenderProgress()
    _run(progress, "krea2.safetensors", 4)

    snapshot = progress.snapshot()
    assert snapshot["active"] is False
    last = snapshot["last"]
    assert last["model"] == "krea2.safetensors"
    assert last["steps"] == 4
    assert last["wall_s"] == snapshot["last_wall_s"]
    assert last["wall_s"] >= 0
    assert last["ended_at"] > 0
    assert last["ceremony"] is False


_FACTS = ("topology", "auto_row", "megapixels", "quant", "attention", "sec_per_step",
          "family", "cfg", "keeps_uncond", "evidence_row", "skipped_cfg_row", "batch",
          "pair_differs", "sample_s", "mean_step_s",
          # The kernels the model pins per block, beside "attention" (issue #30).
          "attention_pins", "attention_pins_ran", "attention_pins_dropped",
          # A re-attach inside the render after a Worker restart (issue #47).
          "reattach", "reattach_s",
          # When the driver first heard from its request (tui/run_story.py).
          "request_since")


def test_the_summary_keeps_where_the_render_ran_and_its_last_step_rate():
    # render_submit passes these at start, so readers of /dgxm/telemetry and
    # the panel can show where the auto table's choice is slow.
    progress = RenderProgress()
    meta = {"model": "krea2.safetensors", "topology": "uly2", "auto_row": 11,
            "megapixels": 2.359, "quant": "fp8", "attention": "SAGE_AUTO"}
    token = progress.start(3, meta, token=object())
    progress.step(1, 3)
    progress.step(2, 3)
    running = progress.snapshot()
    assert {key: running[key] for key in meta} == meta
    progress.step(3, 3)
    final_rate = progress.snapshot()["sec_per_step"]
    progress.finish(token)

    last = progress.snapshot()["last"]
    assert {key: last[key] for key in meta} == meta
    assert last["sec_per_step"] == final_rate
    assert set(last) == {"model", "steps", "wall_s", "started_at", "ended_at", "previous_ended_at",
                         "ceremony", *_FACTS}


def test_the_summary_keeps_the_slowest_rank_sampler_wall_and_its_mean_step():
    # render_result notes the slowest rank's sample_s before the finish, so
    # the record carries a mean step comparable to BENCHMARKS, free of the
    # load and Gate time a cold wall_s holds.
    progress = RenderProgress()
    token = progress.start(8, {"model": "krea2.safetensors", "topology": "cfg2",
                               "auto_row": 15, "evidence_row": 15, "cfg": 1.0,
                               "keeps_uncond": True, "family": "krea2", "batch": 1},
                           token=object())
    for step in range(1, 9):
        progress.step(step, 8)
    progress.note_sample(31.39, token=token)
    progress.finish(token)
    last = progress.snapshot()["last"]
    assert (last["sample_s"], last["mean_step_s"]) == (31.39, 3.924)
    assert (last["auto_row"], last["evidence_row"], last["keeps_uncond"]) == (15, 15, True)
    _run(progress, "next.safetensors", 2)
    assert progress.snapshot()["last"]["sample_s"] is None  # never inherited


def test_an_unkeyed_sampler_wall_belongs_to_the_only_render_in_flight():
    progress = RenderProgress()
    token = progress.start(4, {"model": "m"}, token=object())
    progress.note_sample(10.0)
    progress.finish(token)
    assert progress.snapshot()["last"]["mean_step_s"] == 2.5

    # With two in flight an unkeyed wall has no owner, so it is dropped.
    first = progress.start(4, {"model": "a"}, token=object())
    second = progress.start(4, {"model": "b"}, token=object())
    progress.note_sample(10.0)
    progress.finish(first)
    progress.finish(second)
    assert progress.snapshot()["last"]["sample_s"] is None


def test_an_overlapping_render_never_publishes_another_renders_sampler_wall():
    # Pipelined submissions overlap. Render a reports its wall and finishes;
    # render b, whose facts the record carries, reported none. The record must
    # not show a's wall under b's settings, nor a's wall over b's step count.
    progress = RenderProgress()
    first = progress.start(8, {"model": "a", "topology": "cfg2", "auto_row": 15},
                           token=object())
    second = progress.start(20, {"model": "b", "topology": "uly2", "auto_row": 11},
                            token=object())
    progress.note_sample(31.39, token=first)
    progress.finish(first)
    progress.finish(second)
    last = progress.snapshot()["last"]
    assert (last["model"], last["auto_row"], last["steps"]) == ("b", 11, 20)
    assert (last["sample_s"], last["mean_step_s"]) == (None, None)


def test_a_sampler_wall_keeps_its_own_renders_step_count():
    # Render b, the last start, ran 8 steps. A step of render a, which runs 20,
    # changes neither the count nor the mean that the record gives for b.
    progress = RenderProgress()
    first = progress.start(20, {"model": "a"}, token=object())
    second = progress.start(8, {"model": "b"}, token=object())
    progress.step(1, 20, token=first)
    progress.note_sample(40.0, token=first)
    progress.note_sample(16.0, token=second)
    progress.finish(second)
    progress.finish(first)
    last = progress.snapshot()["last"]
    assert (last["model"], last["steps"]) == ("b", 8)
    assert (last["sample_s"], last["mean_step_s"]) == (16.0, 2.0)


@pytest.mark.parametrize("keyed", [True, False])
def test_the_summary_counts_the_steps_that_ran_not_the_steps_asked_for(keyed):
    # KSampler Advanced at 20 steps with end_at_step 10: the start knows 20, the Worker reports ComfyUI's own total.
    progress = RenderProgress()
    token = progress.start(20, {"model": "m"}, token=object())
    for step in range(1, 11):
        progress.step(step, 10, token=token if keyed else None)
    progress.note_sample(10.0, token=token)
    progress.finish(token)
    last = progress.snapshot()["last"]
    assert (last["steps"], last["mean_step_s"]) == (10, 1.0)


def test_a_step_that_arrives_after_the_results_still_counts_in_the_mean():
    # The step messages and the results take two ways to the driver, so a short render's can cross.
    progress = RenderProgress()
    token = progress.start(4, {"model": "m"}, token=object())
    progress.note_sample(3.0, token=token)
    progress.step(1, 1, token=token)
    progress.finish(token)
    last = progress.snapshot()["last"]
    assert (last["steps"], last["mean_step_s"]) == (1, 3.0)


def test_overlapping_renders_each_keep_the_total_the_worker_reported():
    # Render b, the last start, asked for 8 steps and ran 4; render a asked for 20, ran 10 and steps last.
    progress = RenderProgress()
    first = progress.start(20, {"model": "a"}, token=object())
    second = progress.start(8, {"model": "b"}, token=object())
    for step in range(1, 5):
        progress.step(step, 4, token=second)
        progress.step(step, 10, token=first)
    progress.note_sample(16.0, token=second)
    progress.note_sample(40.0, token=first)
    progress.finish(second)
    assert progress.snapshot()["steps"] == 10
    progress.finish(first)
    last = progress.snapshot()["last"]
    assert (last["model"], last["steps"], last["mean_step_s"]) == ("b", 4, 4.0)


def test_a_render_cancelled_half_way_leaves_no_step_count_behind():
    progress = RenderProgress()
    finished = progress.start(20, {"model": "a"}, token=object())
    progress.step(1, 10, token=finished)
    progress.note_sample(10.0, token=finished)
    progress.finish(finished)
    before = progress.snapshot()["last"]

    cancelled = progress.start(30, {"model": "b"}, token=object())
    progress.step(3, 15, token=cancelled)
    progress.stopped(cancelled)
    progress.finish(cancelled)
    assert progress.snapshot()["last"] == before

    # The next render reports no step, so its own start's count stands.
    following = progress.start(6, {"model": "c"}, token=object())
    progress.note_sample(12.0, token=following)
    progress.finish(following)
    last = progress.snapshot()["last"]
    assert (last["model"], last["steps"], last["mean_step_s"]) == ("c", 6, 2.0)


def test_a_queue_that_never_pauses_keeps_the_records_of_its_live_renders_only():
    """Each start overlaps the render before it, as in a long Pipeline sweep: nothing grows with the queue."""
    progress, pins = RenderProgress(), {"attention_pins": {"sol": 1}}
    running = progress.start(4, {"model": "first"}, token=object())
    for _render in range(50):
        following = progress.start(4, {"model": "next"}, token=object())
        for token, wall in ((running, 8.0), (following, 12.0)):
            progress.note_sample(wall, token=token)
            progress.note_pins(pins, token=token)
        progress.finish(running)
        running = following
    held = progress._state
    assert {name: list(held[name]) for name in ("_render_steps", "_samples", "_pins", "_step_marks")} == {
        name: [running] for name in ("_render_steps", "_samples", "_pins", "_step_marks")}
    # The last start may end first; the summary still has its facts, its sampler wall and its pins.
    last = progress.start(2, {"model": "last"}, token=object())
    progress.note_sample(6.0, token=last)
    progress.note_pins(pins, token=last)
    progress.finish(last)
    progress.finish(running)
    summary = progress.snapshot()["last"]
    assert (summary["model"], summary["sample_s"], summary["mean_step_s"]) == ("last", 6.0, 3.0)
    assert summary["attention_pins"] == {"sol": 1}


def test_a_late_sampler_wall_for_a_finished_render_is_dropped():
    progress = RenderProgress()
    first = progress.start(4, {"model": "a"}, token=object())
    progress.finish(first)
    progress.note_sample(10.0, token=first)
    _run(progress, "b", 2)
    assert progress.snapshot()["last"]["sample_s"] is None


def test_the_rank_results_hand_the_tracker_their_slowest_sampler_wall(monkeypatch):
    from dgx_monarch.nodes import render_result

    tracker = RenderProgress()
    monkeypatch.setattr(telemetry, "render_progress", tracker)
    monkeypatch.setattr(render_result, "verify_cross_rank_signatures", lambda *_args: None)
    monkeypatch.setattr(render_result, "read_latent_result", lambda value: value)
    token = tracker.start(4, {"model": "m"}, token=object())
    import torch

    render_result._finish_render(
        [{"dp_rank": 0, "rank": 0, "latent": torch.zeros(1, 4, 8, 8), "sample_s": 12.0},
         {"rank": 1, "sample_s": 12.5}],
        SimpleNamespace(dp=1), {"samples": torch.zeros(1, 4, 8, 8)}, telemetry_token=token)
    tracker.finish(token)
    assert tracker.snapshot()["last"]["sample_s"] == 12.5
    assert tracker.snapshot()["last"]["mean_step_s"] == 3.125


def test_a_start_without_facts_records_each_as_unknown():
    # Fleet's receiver and older callers start with no facts; the record keeps
    # one shape and says unknown rather than inherit a previous render's.
    progress = RenderProgress()
    token = progress.start(2, {"model": "a", "topology": "uly2", "auto_row": 11},
                           token=object())
    progress.step(1, 2)
    progress.finish(token)
    _run(progress, "b", 0)
    last = progress.snapshot()["last"]
    assert last["model"] == "b"
    assert all(last[key] is None for key in _FACTS)


class _Clock:
    """Settable clocks for the tracker, so step times are exact.

    Times count from a nonzero base: a start stamped 0.0 reads as no stamp.
    The monotonic clock has a base of its own, as on a host, so a time read from
    one clock and used with the other shows. ``wall_step`` is how far the wall
    clock was set, which the monotonic clock never sees.
    """

    def __init__(self, monkeypatch):
        self.now = 1000.0
        self.wall_step = 0.0
        monkeypatch.setattr(telemetry, "time", SimpleNamespace(
            time=lambda: self.now + self.wall_step, monotonic=lambda: self.now - 990.0))

    def at(self, seconds: float) -> None:
        self.now = 1000.0 + seconds


def test_a_second_dp_leader_repeating_a_step_does_not_shrink_the_rate(monkeypatch):
    # In a dp2 render each dp group's result leader sends every step on the
    # same port. The second copy lands milliseconds after the first; timing it
    # would record that gap as the render's seconds per step.
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    token = progress.start(4, {"model": "m", "topology": "dp2"}, token=object())
    live = []
    for step in range(1, 5):
        for leader in range(2):
            clock.at(2.0 * step + 0.01 * leader)
            progress.step(step, 4, token=token)
            live.append(progress.snapshot()["sec_per_step"])
    clock.at(8.05)
    progress.finish(token)

    assert live == [2.0] * 8
    assert progress.snapshot()["last"]["sec_per_step"] == 2.0


def test_a_dp_leader_that_is_behind_does_not_move_the_step_back():
    # The dp groups run without a barrier, so one leader can fall a step or more behind.
    progress = RenderProgress()
    token = progress.start(20, {"model": "m", "topology": "dp2"}, token=object())
    shown = []
    for step in (9, 10, 8, 11, 9, 12):
        progress.step(step, 20, token=token)
        shown.append(progress.snapshot()["step"])

    assert shown == [9, 10, 10, 11, 11, 12]
    assert progress.snapshot()["steps"] == 20


def test_interleaved_fleet_renders_each_time_their_own_steps(monkeypatch):
    # A Fleet wave runs several renders at once, one token each, and their
    # steps interleave on the one tracker. Job a steps every 2 s from t=0 and
    # job b every 3 s from t=0.5; no reading may be the gap between them.
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    clock.at(0.0)
    job_a = progress.start(4, token=object())
    clock.at(0.5)
    job_b = progress.start(4, token=object())
    steps = sorted([(2.0 * k, job_a, k) for k in range(1, 5)]
                   + [(0.5 + 3.0 * k, job_b, k) for k in range(1, 5)])
    live = []
    for at, job, step in steps:
        clock.at(at)
        progress.step(step, 4, token=job)
        live.append((job is job_a, progress.snapshot()["sec_per_step"]))
        if job is job_a and step == 4:
            progress.finish(job_a)
    clock.at(12.6)
    progress.finish(job_b)

    assert {rate for is_a, rate in live if is_a} == {2.0}
    assert {rate for is_a, rate in live if not is_a} == {3.0}
    # Job b stepped last, so the record carries its rate.
    assert progress.snapshot()["last"]["sec_per_step"] == 3.0


def test_two_fleet_jobs_stepping_together_record_the_step_time(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    jobs = [progress.start(4, token=object()) for _ in range(2)]
    for step in range(1, 5):
        for offset, job in enumerate(jobs):
            clock.at(2.0 * step + 0.02 * offset)
            progress.step(step, 4, token=job)
    clock.at(8.1)
    for job in jobs:
        progress.finish(job)

    assert progress.snapshot()["last"]["sec_per_step"] == 2.0


def test_overlapping_renders_record_the_last_starts_facts_as_they_do_its_model():
    progress = RenderProgress()
    first = progress.start(4, {"model": "a", "topology": "uly2", "auto_row": 11},
                           token=object())
    second = progress.start(4, {"model": "b", "topology": "cfg2", "auto_row": 20},
                            token=object())
    progress.finish(first)
    progress.finish(second)
    last = progress.snapshot()["last"]
    assert (last["model"], last["topology"], last["auto_row"]) == ("b", "cfg2", 20)


def test_the_next_render_replaces_the_retained_summary_and_survives_its_start():
    progress = RenderProgress()
    _run(progress, "first.safetensors", 2)
    first = progress.snapshot()["last"]

    token = progress.start(6, {"model": "second.safetensors"}, token=object())
    # The previous render's summary stays readable while the next one runs.
    assert progress.snapshot()["last"] == first
    progress.finish(token)

    last = progress.snapshot()["last"]
    assert last["model"] == "second.safetensors"
    assert last["steps"] == 6
    assert last["ended_at"] >= first["ended_at"]
    assert first["previous_ended_at"] is None and last["previous_ended_at"] == first["ended_at"]


def _finished_then_started(monkeypatch) -> tuple[RenderProgress, dict, object]:
    """A tracker with one finished 8 step render and a 50 step one that is 3 s and 3 steps in."""
    clock, tracker = _Clock(monkeypatch), RenderProgress()
    monkeypatch.setattr(telemetry, "render_progress", tracker)
    _run(tracker, "finished.safetensors", 8)
    finished = tracker.snapshot()["last"]
    clock.at(100.0)
    token = tracker.start(50, {"model": "stopped.safetensors"}, token=object())
    for step in range(1, 4):
        clock.at(100.0 + step)
        tracker.step(step, 50, token=token)
    return tracker, finished, token


def _pending(token: object, collect=lambda *_args, **_kwargs: []) -> PendingRender:
    return PendingRender(
        SimpleNamespace(collect_sample=collect), object(),
        SimpleNamespace(__exit__=lambda *_args: None), None, {}, 1.0, "render",
        lambda *_args: {"samples": "done"}, telemetry_token=token)


@pytest.mark.parametrize("how", ["abandoned", "failed", "cancelled"])
def test_a_stopped_render_leaves_the_last_finished_summary(monkeypatch, how):
    # Shown as the last render, it would read as 50 steps in the seconds until the Cancel.
    tracker, finished, token = _finished_then_started(monkeypatch)
    flag = comfy_interrupt_helpers.install(monkeypatch)
    monkeypatch.setattr(mesh_setup, "abandon_sample", lambda _future: None)
    monkeypatch.setattr(mesh_setup, "release_sample", lambda _future: None)

    def fails(*_args, **_kwargs):
        raise RuntimeError("a Worker failed")

    if how == "abandoned":
        _pending(token).abandon()
    elif how == "failed":
        with pytest.raises(RuntimeError, match="a Worker failed"):
            _pending(token, fails).result()
    else:
        flag.interrupt_current_processing()
        with pytest.raises(comfy_interrupt_helpers.InterruptProcessingException):
            _pending(token).result()

    snapshot = tracker.snapshot()
    assert snapshot["active"] is False
    assert snapshot["last"] == finished and snapshot["last_wall_s"] == finished["wall_s"]
    # The end of the stopped render is kept apart, for a reader that saw it run.
    assert (finished["ended_at"], snapshot["render_ended_at"]) == (1000.0, 1103.0)


def test_a_render_whose_result_was_read_replaces_the_summary(monkeypatch):
    tracker, finished, token = _finished_then_started(monkeypatch)
    comfy_interrupt_helpers.install(monkeypatch)
    monkeypatch.setattr(mesh_setup, "release_sample", lambda _future: None)

    assert _pending(token).result() == {"samples": "done"}

    snapshot = tracker.snapshot()
    assert (snapshot["last"]["model"], snapshot["last"]["steps"]) == ("stopped.safetensors", 50)
    assert snapshot["last"]["wall_s"] == 3.0
    assert snapshot["last"]["previous_ended_at"] == finished["ended_at"] == 1000.0
    assert snapshot["render_ended_at"] == snapshot["last"]["ended_at"] == 1103.0


def test_a_refused_submit_leaves_the_last_finished_summary(monkeypatch):
    # The tracker starts before the Workers price the render, so a refusal ends it with no step.
    clock = _Clock(monkeypatch)

    def refuse(*_args, **_kwargs):
        clock.at(7.0)
        raise RuntimeError("the Workers refused the price")

    spec = _stub_direct_submit(monkeypatch, _real_handle(), refuse)
    tracker = RenderProgress()
    monkeypatch.setattr(telemetry, "render_progress", tracker)
    _run(tracker, "finished.safetensors", 8)
    finished = tracker.snapshot()["last"]

    with pytest.raises(RuntimeError, match="refused the price"):
        common.submit_render(spec, {}, {"samples": object()}, cfg_value=1.0, steps_hint=50,
                             handoff=PendingRenderHandoff())

    snapshot = tracker.snapshot()
    assert snapshot["active"] is False and snapshot["last"] == finished
    assert (finished["ended_at"], snapshot["render_ended_at"]) == (1000.0, 1007.0)


def test_only_the_render_the_record_describes_decides_whether_it_is_written():
    # Overlapping renders drain into one record with the last start's facts. When that render
    # stopped there is nothing true to write, though the one beside it finished.
    progress = RenderProgress()
    _run(progress, "before", 2)
    before = progress.snapshot()["last"]
    first = progress.start(4, {"model": "a"}, token=object())
    second = progress.start(8, {"model": "b"}, token=object())
    progress.stopped(second)
    progress.finish(second)
    progress.finish(first)
    assert progress.snapshot()["last"] == before

    first = progress.start(4, {"model": "a"}, token=object())
    progress.stopped(first)
    second = progress.start(8, {"model": "b"}, token=object())
    progress.finish(first)
    progress.stopped(first)  # a render that already ended marks nothing
    progress.finish(second)
    assert progress.snapshot()["last"]["model"] == "b"

    _run(progress, "after", 2)  # the mark ends with its render
    assert progress.snapshot()["last"]["model"] == "after"


def test_a_first_render_that_stopped_leaves_no_summary():
    progress = RenderProgress()
    token = progress.start(8, {"model": "m"}, token=object())
    progress.stopped(token)
    progress.finish(token)
    snapshot = progress.snapshot()
    assert "last" not in snapshot and snapshot["last_wall_s"] is None

    _run(progress, "next", 2)
    assert progress.snapshot()["last"]["previous_ended_at"] == snapshot["render_ended_at"]


@pytest.mark.parametrize("wall_step", [-600.0, 3600.0])
def test_a_clock_set_during_a_render_changes_no_render_time_and_no_step_time(monkeypatch, wall_step):
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    token = progress.start(2, {"model": "m"}, token=object())
    clock.at(20.0)
    progress.step(1, 2, token=token)
    clock.wall_step = wall_step
    clock.at(40.0)
    progress.step(2, 2, token=token)
    running = progress.snapshot()
    assert running["sec_per_step"] == 20.0
    # Both stamps stay wall times: a reader compares them with a clock.
    assert (running["started"], running["last_step_t"]) == (1000.0, 1040.0 + wall_step)
    clock.at(60.0)
    progress.finish(token)

    snapshot = progress.snapshot()
    last = snapshot["last"]
    assert last["wall_s"] == snapshot["last_wall_s"] == 60.0 and last["sec_per_step"] == 20.0
    assert (last["started_at"], last["ended_at"]) == (1000.0, 1060.0 + wall_step)


def test_a_step_without_its_renders_token_is_timed_past_a_clock_that_was_set(monkeypatch):
    # Such a step has no mark of its own, so it is timed from the last step that counted.
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    token = progress.start(3, {"model": "m"}, token=object())
    clock.wall_step = -600.0
    clock.at(5.0)
    progress.step(1, 3)
    assert progress.snapshot()["sec_per_step"] == 5.0
    clock.wall_step = 3600.0
    clock.at(10.0)
    progress.step(2, 3)
    assert progress.snapshot()["sec_per_step"] == 5.0
    progress.finish(token)


def test_a_step_without_a_token_is_timed_from_the_step_that_counted_before_it(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    token = progress.start(3, {"model": "m"}, token=object())
    clock.at(5.0)
    progress.step(1, 3, token=token)
    clock.at(12.0)
    progress.step(2, 3)
    assert progress.snapshot()["sec_per_step"] == 7.0
    progress.finish(token)


def test_overlapping_renders_are_timed_from_the_oldest_start(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    first = progress.start(2, {"model": "a"}, token=object())
    clock.at(30.0)
    second = progress.start(2, {"model": "b"}, token=object())
    clock.at(50.0)
    progress.finish(first)
    clock.at(70.0)
    progress.finish(second)
    last = progress.snapshot()["last"]
    assert (last["model"], last["started_at"], last["wall_s"]) == ("b", 1000.0, 70.0)


def test_a_clock_set_after_the_gate_keeps_its_render_a_first_render(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = RenderProgress()
    progress.note_ceremony()
    progress.close_ceremony()
    clock.wall_step = 3600.0
    clock.at(1.0)
    _run(progress, "cold.safetensors", 2)
    assert progress.snapshot()["last"]["ceremony"] is True

    progress.note_ceremony()
    progress.close_ceremony()
    clock.wall_step = -3600.0
    clock.at(2.0 + telemetry._CEREMONY_CLAIM_S)  # the claim is too old, whatever the wall clock says
    _run(progress, "warm.safetensors", 2)
    assert progress.snapshot()["last"]["ceremony"] is False


def test_the_ceremony_flag_covers_the_proof_legs_and_the_render_they_cleared():
    progress = RenderProgress()
    progress.note_ceremony()
    _run(progress, "cold.safetensors", 2)          # a gate proof leg
    assert progress.snapshot()["last"]["ceremony"] is True

    progress.close_ceremony()
    _run(progress, "cold.safetensors", 20)         # the operator's own render
    assert progress.snapshot()["last"]["ceremony"] is True

    _run(progress, "cold.safetensors", 20)         # the warm render after it
    assert progress.snapshot()["last"]["ceremony"] is False


def test_an_active_ceremony_render_says_so_while_it_runs():
    progress = RenderProgress()
    progress.note_ceremony()
    progress.close_ceremony()
    progress.start(20, {"model": "cold.safetensors"}, token=object())

    assert progress.snapshot()["ceremony"] is True


def test_a_ceremony_on_another_thread_is_not_this_threads_first_render():
    progress = RenderProgress()
    progress.note_ceremony()
    seen = []

    def unrelated():
        token = progress.start(4, {"model": "warm.safetensors"}, token=object())
        seen.append(progress.snapshot()["ceremony"])
        progress.finish(token)

    thread = threading.Thread(target=unrelated)
    thread.start()
    thread.join(timeout=5)

    assert seen == [False]
    assert progress.snapshot()["last"]["ceremony"] is False


def test_a_plain_render_overlapping_a_ceremony_never_inherits_its_flag():
    # Only a ceremony member carries the flag (RenderProgress.start): a Fleet
    # render that overlaps a gate must not inherit it.
    progress = RenderProgress()
    progress.note_ceremony()
    ceremony_token = progress.start(2, {"model": "cold.safetensors"}, token=object())
    assert progress.snapshot()["ceremony"] is True

    plain: dict = {}

    def fleet_render():
        plain["token"] = progress.start(4, {"model": "warm.safetensors"}, token=object())
        plain["seen_while_gate_runs"] = progress.snapshot()["ceremony"]

    thread = threading.Thread(target=fleet_render)
    thread.start()
    thread.join(timeout=5)

    # The display flag stays up while the ceremony member is active...
    assert plain["seen_while_gate_runs"] is True
    progress.close_ceremony()
    progress.finish(ceremony_token)
    # ...and drops when it finishes, though the plain render still runs.
    assert progress.snapshot()["ceremony"] is False
    progress.finish(plain["token"])
    # The drained bundle contained the ceremony, so its one record says so.
    assert progress.snapshot()["last"]["ceremony"] is True

    finished = []

    def later_fleet_render():
        token = progress.start(4, {"model": "warm.safetensors"}, token=object())
        finished.append(progress.snapshot()["ceremony"])
        progress.finish(token)

    thread = threading.Thread(target=later_fleet_render)
    thread.start()
    thread.join(timeout=5)
    # Nothing leaks past the bundle into an unrelated later render.
    assert finished == [False]
    assert progress.snapshot()["last"]["ceremony"] is False


def test_a_pipelined_render_after_the_claim_was_spent_is_not_a_ceremony():
    # On one thread: the operator's render spends the one-shot claim, and a
    # pipelined submission that overlaps it must not inherit the flag.
    progress = RenderProgress()
    progress.note_ceremony()
    progress.close_ceremony()

    operator = progress.start(20, {"model": "cold.safetensors"}, token=object())
    assert progress.snapshot()["ceremony"] is True
    pipelined = progress.start(20, {"model": "cold.safetensors"}, token=object())

    progress.finish(operator)
    # The claim's render is gone; the pipelined one runs unflagged.
    assert progress.snapshot()["ceremony"] is False
    progress.finish(pipelined)
    assert progress.snapshot()["last"]["ceremony"] is True

    _run(progress, "cold.safetensors", 20)
    assert progress.snapshot()["last"]["ceremony"] is False


def test_an_inner_gate_finishing_first_leaves_the_outer_window_open():
    progress = RenderProgress()
    progress.note_ceremony()
    progress.note_ceremony()

    progress.close_ceremony()
    _run(progress, "cold.safetensors", 2)          # still inside the outer gate
    assert progress.snapshot()["last"]["ceremony"] is True

    progress.close_ceremony()
    _run(progress, "cold.safetensors", 20)         # the render both gates cleared
    assert progress.snapshot()["last"]["ceremony"] is True

    _run(progress, "cold.safetensors", 20)
    assert progress.snapshot()["last"]["ceremony"] is False


def test_a_gate_that_refused_the_render_lets_its_claim_expire(monkeypatch):
    # The FSDP proof path raises instead of rendering, so nothing spends the
    # claim. Hours later it must not label a warm render a first render.
    monkeypatch.setattr(telemetry, "_CEREMONY_CLAIM_S", 0.0)
    progress = RenderProgress()
    progress.note_ceremony()
    progress.close_ceremony()

    _run(progress, "warm.safetensors", 20)
    assert progress.snapshot()["last"]["ceremony"] is False


def test_reset_forgets_a_window_the_gate_left_open(monkeypatch):
    tracker = RenderProgress()
    monkeypatch.setattr(telemetry, "render_progress", tracker)
    first_render.gate_started("unknown")
    first_render.reset()

    _run(tracker, "warm.safetensors", 20)
    assert tracker.snapshot()["last"]["ceremony"] is False


def test_the_snapshot_publishes_no_private_bookkeeping():
    progress = RenderProgress()
    progress.note_ceremony()
    token = progress.start(2, {"model": "m"}, token=object())
    assert not [key for key in progress.snapshot() if key.startswith("_")]
    progress.finish(token)
    assert not [key for key in progress.snapshot() if key.startswith("_")]


def test_the_panel_hides_an_all_pass_chip_only_after_a_plain_render():
    source = PANEL.read_text()
    gates = source[source.index("    // gates"):source.index("    // recent events")]
    # A FAIL or a waiver is signal: the quiet branch is reachable only when
    # every verdict is a PASS, no waiver exists, and no ceremony ran.
    assert 'verdict === "PASS"' in gates
    assert "!waivers" in gates
    assert "!ceremonyRender" in gates
    assert "gates for this render: " in gates


def test_the_timeline_is_a_passive_reader_of_comfys_own_event_stream():
    source = TIMELINE.read_text()
    for event in ("execution_start", "executing", "execution_success",
                  "execution_error", "execution_interrupted"):
        assert event in source
    # No route, no poll, no write: the recorder only listens.
    assert "fetchApi" not in source
    assert "setInterval" not in source
    for text in (source, TIMELINE_MODEL.read_text()):
        assert "\u2014" not in text  # em dash
        assert "\u2013" not in text  # en dash
    assert 'from "./dgx_monarch_timeline_model.js"' in source
    panel = PANEL.read_text()
    assert "startTimelineRecording();" in panel
    render_body = panel[panel.index("render: (container)"):panel.index("destroy: ()")]
    assert "startTimelineRecording" not in render_body


def test_the_collapsed_block_survives_the_poll_that_redraws_the_panel():
    panel = PANEL.read_text()
    # As in the consent zone: one <details> element for the tab's lifetime,
    # moved by replaceChildren instead of rebuilt. A fresh el("details", ...)
    # per poll would close the block every 2.5 s.
    assert panel.count('el("details"') == 1
    zone = panel[panel.index("function ensureDetailsZone()"):panel.index("async function refresh")]
    assert "if (detailsZone) return;" in zone
    assert 'el("details"' in zone
    assert "detailsTimeline.replaceChildren(" in zone
    assert "detailsLedger.textContent =" in zone


def _drive_recorder(script: str):
    """Run the real recorder module under node and return what it printed."""
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; JS recorder check skipped")
    driver = (
        "import { createTimelineRecorder } from "
        f"{json.dumps(TIMELINE_MODEL.as_uri())};\n"
        "let clock = 0;\n"
        "const recorder = createTimelineRecorder({ clock: () => (clock += 500) });\n"
        + script
        + "process.stdout.write(JSON.stringify(recorder.last()));\n"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", driver],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def test_the_recorder_reads_the_detail_shape_comfy_actually_sends():
    # ComfyUI dispatches `executing` with the node id as the detail, not the
    # message object, and null when the last node is done. A recorder that read
    # detail.node would record nothing and raise no error.
    recorded = _drive_recorder(
        'recorder.open("abc");\n'
        'recorder.executing("4");\n'
        'recorder.executing("7");\n'
        'recorder.end("abc");\n'
        "recorder.executing(null);\n"
    )
    assert recorded["truncated"] is False
    assert [row["label"] for row in recorded["rows"]] == ["node 4", "node 7"]
    assert [row["seconds"] for row in recorded["rows"]] == [0.5, 0.5]


def test_the_recorder_survives_a_missed_execution_start_and_a_message_shaped_detail():
    recorded = _drive_recorder(
        'recorder.executing("11");\n'                       # no execution_start
        'recorder.executing({ node: "12" });\n'             # a shape change
        "recorder.end();\n"
    )
    assert [row["label"] for row in recorded["rows"]] == ["node 11", "node 12"]


def test_a_prompt_that_ran_no_nodes_leaves_the_previous_timeline_alone():
    recorded = _drive_recorder(
        'recorder.open("first");\n'
        'recorder.executing("3");\n'
        'recorder.end("first");\n'
        'recorder.open("cached");\n'
        'recorder.end("cached");\n'
        "recorder.executing(null);\n"
    )
    assert [row["label"] for row in recorded["rows"]] == ["node 3"]


def _drive_timeline(events: list) -> list:
    """Send one tab's events, in ComfyUI's order, through the shipped listener; its timeline after each."""
    node = shutil.which("node")
    if node is None:  # pragma: no cover - environment dependent
        pytest.skip("node not installed; JS recorder check skipped")
    driver = f"""
import {{ registerHooks }} from 'node:module';
registerHooks({{ resolve(specifier, context, next) {{
  const name = specifier.match(/\\/scripts\\/(app|api)\\.js$/)?.[1];
  return name ? {{ url: `data:text/javascript,export const ${{name}} = globalThis.fake_${{name}};`,
                  shortCircuit: true }} : next(specifier, context);
}} }});
let clock = 0;
globalThis.performance = {{ now: () => clock }};
globalThis.fake_app = {{ graph: {{ getNodeById: () => null }} }};
globalThis.fake_api = new EventTarget();
const {{ lastTimeline, startTimelineRecording }} = await import({json.dumps(TIMELINE.as_uri())});
startTimelineRecording();
const seen = [];
for (const [at, name, detail] of {json.dumps(events)}) {{
  clock = at * 1000;
  fake_api.dispatchEvent(new CustomEvent(name, {{ detail }}));
  seen.push(lastTimeline()?.rows.map((row) => [row.label, row.seconds]) ?? null);
}}
process.stdout.write(JSON.stringify(seen));
"""
    result = subprocess.run([node, "--input-type=module", "-e", driver],
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode != 0:  # pragma: no cover - surfaced only on a real break
        if "registerHooks" in result.stderr:
            pytest.skip("node lacks module.registerHooks (Node 22.15 or later)")
        raise AssertionError(f"node driver failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _node_starts(at: float, prompt: str, node: str) -> list:
    # execution.py sends the pair in one go: the progress report names the prompt, `executing` only the node.
    running = {node: {"state": "running", "value": 0, "max": 1, "node_id": node, "prompt_id": prompt}}
    return [[at, "progress_state", {"prompt_id": prompt, "nodes": running}], [at, "executing", node]]


def test_two_prompts_at_once_keep_their_own_rows():
    # --max-concurrent-workflows 2: B runs while A waits for its API node, and A ends first.
    events = [
        [0, "execution_start", {"prompt_id": "A"}], *_node_starts(0, "A", "api"),
        [1, "execution_start", {"prompt_id": "B"}], *_node_starts(1, "B", "load"), *_node_starts(2, "B", "sample"),
        [3, "progress_state", {"prompt_id": "A", "nodes": {}}], *_node_starts(3, "A", "save"),
        [4, "execution_success", {"prompt_id": "A"}], [4, "executing", None],
        *_node_starts(8, "B", "decode"),
        [9, "execution_success", {"prompt_id": "B"}], [9, "executing", None],
    ]
    seen = _drive_timeline(events)
    first = [["node api", 3], ["node save", 1]]
    assert seen[events.index([4, "execution_success", {"prompt_id": "A"}])] == first
    assert seen[-3] == first  # B still runs
    assert seen[-1] == [["node load", 1], ["node sample", 6], ["node decode", 1]]


def test_another_tabs_interrupted_prompt_does_not_end_this_tabs_recording():
    # ComfyUI sends execution_interrupted to every tab.
    seen = _drive_timeline([
        [0, "execution_start", {"prompt_id": "mine"}], *_node_starts(0, "mine", "sample"),
        [2, "execution_interrupted", {"prompt_id": "other"}],
        [5, "execution_success", {"prompt_id": "mine"}],
    ])
    assert seen[-2] is None
    assert seen[-1] == [["node sample", 5]]
